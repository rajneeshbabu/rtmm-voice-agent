"""Simulated real-time client: streams paced mic audio + webcam frames over the same
WebSocket protocol as the browser, speaks the scripted turns, barges in, and measures
latency *from the client's point of view*.

Client-side metrics (all on the client clock, so no clock-sync assumptions):
  ttfab_client_ms   last voiced sample of the question sent -> first assistant audio packet received
  bargein_client_ms first voiced sample of the interruption sent -> `interrupt` received
                    (the client flushes its playout buffer on receipt, so this is the
                    time until the assistant goes silent)
  stale_packets     assistant audio packets of a cancelled turn that arrived after interrupt

Optional network emulation (one-way delay + jitter, order preserving) and residual
echo (assistant audio leaking back into the mic after AEC) to test robustness.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import random
import time
from pathlib import Path

import numpy as np
import websockets

from agent.protocol import AUDIO_IN, AUDIO_OUT, VIDEO_IN, pack, unpack
from bench import scene as S

SR = 16000
CHUNK = 320  # 20 ms
ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "audio_cache"


_NUM = {"one": "1", "two": "2", "three": "3", "four": "4", "five": "5"}


def _says(resp: str, word: str) -> bool:
    """Real VLMs say '3' as often as 'three'."""
    return word in resp or (word in _NUM and _NUM[word] in resp)


def now_ms() -> float:
    return time.time() * 1000


def speech_clip(text: str) -> np.ndarray:
    """Synthesise (and cache) the user's utterance with a Piper voice."""
    import soundfile as sf

    CACHE.mkdir(exist_ok=True)
    f = CACHE / (text.replace(" ", "_") + ".wav")
    if not f.exists():
        from agent.models import TTS_DIR
        from agent.tts.engines import SherpaTTS
        tts = SherpaTTS(TTS_DIR, 2, speed=1.0)
        x = tts.synth(text)
        if tts.sample_rate != SR:
            import scipy.signal as sps
            x = sps.resample_poly(x, SR, tts.sample_rate)
        sf.write(f, x, SR)
    x, _ = sf.read(f, dtype="float32")
    # trim to voiced region so "end of utterance" ground truth is exact
    env = np.convolve(np.abs(x), np.ones(160) / 160, "same")
    idx = np.where(env > 0.01)[0]
    return x[idx[0]: idx[-1] + 1] * 0.6


class Link:
    """Order-preserving delayed pipe for network emulation."""

    def __init__(self, delay_ms: float, jitter_ms: float, send):
        self.delay, self.jitter, self.send = delay_ms, jitter_ms, send
        self.q: asyncio.Queue = asyncio.Queue()
        self.last_due = 0.0

    def put(self, item):
        if self.delay <= 0 and self.jitter <= 0:
            return self.send(item)
        due = time.perf_counter() + (self.delay + random.uniform(0, self.jitter)) / 1000
        self.last_due = due = max(due, self.last_due)
        self.q.put_nowait((due, item))
        return None

    async def run(self):
        while True:
            due, item = await self.q.get()
            d = due - time.perf_counter()
            if d > 0:
                await asyncio.sleep(d)
            r = self.send(item)
            if asyncio.iscoroutine(r):
                await r


class SimClient:
    def __init__(self, url, seed=0, snr_db=25.0, net_delay=0.0, net_jitter=0.0, echo_db=None,
                 turns=None, duration=None, video_fps=S.FPS, record: str | None = None):
        self.url, self.seed = url, seed
        self.rng = np.random.default_rng(seed)
        self.snr = snr_db
        self.turns = turns if turns is not None else S.TURNS
        self.duration = duration or S.DURATION
        self.fps = video_fps
        self.net_delay, self.net_jitter = net_delay, net_jitter
        self.echo_gain = None if echo_db is None else 10 ** (echo_db / 20)
        self.renderer = S.Renderer(seed)
        self.events: list[dict] = []
        self.results: list[dict] = []
        self.bargeins: list[dict] = []
        self.speech: list[tuple[int, np.ndarray, dict]] = []  # (start_sample, clip, meta)
        self.playout = np.zeros(0, np.float32)
        self.cur_out_turn = 0
        self.dead_turns: set[int] = set()
        self.first_audio: dict[int, float] = {}
        self.pending_interrupt: dict | None = None
        self.stale = 0
        self.rec_in: list[np.ndarray] = []
        self.rec_out: list[tuple[float, np.ndarray]] = []
        self.rec_play: list[np.ndarray] = []   # what the simulated speaker played, per 20 ms
        self.record = record
        self.hello = None

    # ------------------------------------------------------------------ helpers
    def _schedule(self, t_s: float, text: str, meta: dict):
        clip = speech_clip(text)
        start = int(t_s * SR)
        self.speech.append((start, clip, meta | {"text": text, "start_sample": start,
                                                  "end_sample": start + len(clip)}))

    def _mic(self, n0: int, n: int) -> np.ndarray:
        x = np.zeros(n, np.float32)
        for start, clip, meta in self.speech:
            a, b = max(n0, start), min(n0 + n, start + len(clip))
            if a < b:
                x[a - n0:b - n0] += clip[a - start:b - start]
        speech_rms = 0.6 * 0.08
        x += self.rng.normal(0, speech_rms / 10 ** (self.snr / 20), n).astype(np.float32)
        if self.echo_gain is not None and len(self.playout):
            m = min(n, len(self.playout))
            x[:m] += self.echo_gain * self.playout[:m]
        if self.record:
            play = np.zeros(n, np.float32)
            m = min(n, len(self.playout))
            play[:m] = self.playout[:m]
            self.rec_play.append(play)
        if len(self.playout):
            self.playout = self.playout[n:]
        return x

    # ------------------------------------------------------------------ tasks
    async def _audio_tx(self, up: Link, t0: float):
        seq, n0 = 0, 0
        total = int(self.duration * SR)
        while n0 < total:
            # like a real microphone, a chunk can only be sent once its *last* sample
            # has been captured: send at (chunk end) on the wall clock
            due = t0 + (n0 + CHUNK) / SR
            d = due - time.perf_counter()
            if d > 0:
                await asyncio.sleep(d)
            ts = now_ms()                       # capture time of the chunk's last sample
            x = self._mic(n0, CHUNK)
            if self.record:
                self.rec_in.append(x.copy())
            # ground-truth client times for speech boundaries inside this chunk
            for _, _, meta in self.speech:
                for key, s in (("start", meta["start_sample"]), ("end", meta["end_sample"])):
                    if n0 <= s < n0 + CHUNK and f"{key}_client" not in meta:
                        meta[f"{key}_client"] = ts - (n0 + CHUNK - s) / SR * 1000
            r = up.put(pack(AUDIO_IN, seq, ts - CHUNK / SR * 1000, (np.clip(x, -1, 1) * 32767).astype("<i2").tobytes()))
            if asyncio.iscoroutine(r):
                await r
            seq += 1
            n0 += CHUNK
            if self.pending_interrupt and "first_audio_client" in self.pending_interrupt:
                pi = self.pending_interrupt
                at = (pi["first_audio_client"] - self.t0_wall) / 1000 + pi["after"]
                self._schedule(at, pi["text"], {"kind": "interrupt", "turn": pi["turn"],
                                                "expect": pi["expect"]})
                self.pending_interrupt = None

    async def _video_tx(self, up: Link, t0: float):
        i = 0
        while True:
            due = t0 + i / self.fps
            if due - t0 > self.duration:
                return
            d = due - time.perf_counter()
            if d > 0:
                await asyncio.sleep(d)
            t = time.perf_counter() - t0
            frame = S.jpeg(self.renderer.render(t))
            r = up.put(pack(VIDEO_IN, i, now_ms(), frame))
            if asyncio.iscoroutine(r):
                await r
            i += 1

    def _on_rx(self, msg):
        ts = now_ms()
        if isinstance(msg, bytes):
            p = unpack(msg)
            if p.kind != AUDIO_OUT:
                return
            if p.turn_id in self.dead_turns:
                self.stale += 1
                return
            if p.turn_id not in self.first_audio:
                self.first_audio[p.turn_id] = ts
                if self.pending_interrupt and "first_audio_client" not in self.pending_interrupt:
                    self.pending_interrupt["first_audio_client"] = ts
            pcm = np.frombuffer(p.payload, "<i2").astype(np.float32) / 32768
            self.playout = np.concatenate([self.playout, pcm])
            if self.record:
                self.rec_out.append((ts, pcm))
            return
        ev = json.loads(msg)
        ev["_rx"] = ts
        self.events.append(ev)
        if ev["type"] == "hello":
            self.hello = ev
        elif ev["type"] == "interrupt":
            self.dead_turns.add(ev["turn_id"])
            self.playout = np.zeros(0, np.float32)        # flush playout immediately
            ev["_flushed"] = now_ms()

    async def run(self) -> dict:
        async with websockets.connect(self.url, max_size=8 * 2 ** 20, compression=None) as ws:
            up = Link(self.net_delay, self.net_jitter, ws.send)
            down = Link(self.net_delay, self.net_jitter, self._on_rx)
            aux = [asyncio.create_task(up.run()), asyncio.create_task(down.run())]

            async def rx():
                async for m in ws:
                    down.put(m)
            rx_t = asyncio.create_task(rx())
            while self.hello is None:
                await asyncio.sleep(0.01)
            # schedule scripted questions
            for i, t in enumerate(self.turns):
                self._schedule(t.at, t.text, {"kind": "question", "idx": i, "expect": t.expect})
            t0 = time.perf_counter()
            self.t0_wall = now_ms()
            self._interrupt_plan = {i: t for i, t in enumerate(self.turns) if t.interrupt}
            watch = asyncio.create_task(self._watch_interrupts())
            await asyncio.gather(self._audio_tx(up, t0), self._video_tx(up, t0))
            await asyncio.sleep(3.0)
            for t in (watch, rx_t, *aux):
                t.cancel()
        return self._score()

    async def _watch_interrupts(self):
        """Arm an interruption as soon as the matching question has been spoken."""
        armed = set()
        while True:
            await asyncio.sleep(0.01)
            for start, clip, meta in list(self.speech):
                i = meta.get("idx")
                if meta["kind"] == "question" and i in self._interrupt_plan and i not in armed \
                        and "end_client" in meta:
                    t = self._interrupt_plan[i]
                    armed.add(i)
                    self.pending_interrupt = {"text": t.interrupt, "after": t.interrupt_after,
                                              "turn": i, "expect": t.interrupt_expect}

    # ------------------------------------------------------------------ scoring
    def _score(self) -> dict:
        finals = [e for e in self.events if e["type"] == "turn_metrics"]
        barges = [e for e in self.events if e["type"] == "barge_in"]
        interrupts = [e for e in self.events if e["type"] == "interrupt"]
        utter = sorted((m for _, _, m in self.speech), key=lambda m: m["start_sample"])
        turns = []
        for m in utter:
            # the server turn whose transcript was finalised right after this utterance ended
            cands = [f for f in finals if f.get("speech_end_client", 0) >= m["start_client"]
                     and abs(f["speech_end_client"] - m["end_client"]) < 600]
            f = cands[0] if cands else None
            rec = {"kind": m["kind"], "said": m["text"], "expect": m["expect"]}
            if f:
                resp = f.get("response", "").lower()
                fa = self.first_audio.get(f["turn_id"])
                rec.update(turn_id=f["turn_id"], heard_as=f.get("transcript"), response=f.get("response"),
                           cancelled=f.get("cancelled"), spec_hit=f.get("spec_hit"),
                           ttfab_server_ms=f.get("ttfab_server_ms"), breakdown=f.get("breakdown_ms"),
                           image_tokens=f.get("image_tokens"),
                           vad_end_lag_ms=round(f["speech_end_client"] - m["end_client"], 1),
                           ttfab_client_ms=None if fa is None else round(fa - m["end_client"], 1),
                           correct=all(_says(resp, w) for w in m["expect"]))
            else:
                rec.update(missing=True, correct=False)
            turns.append(rec)
        for b, it in zip(barges, interrupts):
            onset = next((m for m in utter if m["kind"] == "interrupt"
                          and abs(m["start_client"] - b["speech_onset_client"]) < 400), None)
            self.bargeins.append({
                "turn_id": b["turn_id"], "server_detect_ms": b["detect_ms"], "server_cancel_ms": b["cancel_ms"],
                "client_ms": None if onset is None else round(it["_rx"] - onset["start_client"], 1),
                "vad_onset_error_ms": None if onset is None else round(b["speech_onset_client"] - onset["start_client"], 1),
                "heard": b.get("heard")})
        stats = next((e["stats"] for e in reversed(self.events) if e["type"] == "keyframe"), {})
        return {"turns": turns, "bargeins": self.bargeins, "stale_packets": self.stale,
                "vision": stats, "events": len(self.events)}


async def amain(a):
    c = SimClient(a.url, a.seed, a.snr, a.delay, a.jitter, a.echo_db, record=a.record)
    res = await c.run()
    if a.record:
        import soundfile as sf
        sf.write(a.record + "_in.wav", np.concatenate(c.rec_in), SR)
        json.dump({"t0_wall": c.t0_wall, "out": [(t, len(p)) for t, p in c.rec_out]},
                  open(a.record + "_out_index.json", "w"))
        np.save(a.record + "_out.npy", np.concatenate([p for _, p in c.rec_out]) if c.rec_out else np.zeros(0))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="ws://localhost:8765/ws")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--snr", type=float, default=25)
    ap.add_argument("--delay", type=float, default=0)
    ap.add_argument("--jitter", type=float, default=0)
    ap.add_argument("--echo-db", type=float, default=None)
    ap.add_argument("--record", default=None)
    asyncio.run(amain(ap.parse_args()))
