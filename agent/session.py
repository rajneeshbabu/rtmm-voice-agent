"""Per-connection orchestrator.

Data flow (each arrow is a queue or an event, never a direct blocking call):

  WS recv ─┬─ audio_q ─► [audio thread] VAD+endpointer+ASR ─► events ─┐
           └─ video_q (latest-wins) ─► [vision thread] gate/keyframes ─┤
                                                                       ▼
                                              Session.on_* (turn state machine)
                                                                       │
                                         TurnRunner (VLM ─► chunker ─► TTS ─► paced WS send)

Turn state machine:
  speculative pause ─► start gated runner (VLM+TTS prefetch, audio held)
  user resumes      ─► cancel speculative runner
  end-of-utterance  ─► same transcript? open gate : cancel + start fresh runner
  onset while agent active ─► BARGE-IN: interrupt client, cancel runner, truncate history
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from dataclasses import replace
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .audio.frontend import AudioFrontend, FrontendEvent
from .audio.vad import Endpointer
from .config import Config
from .events import EventBus, now_ms
from .llm.base import TurnInput
from .pipeline.turn import TurnRunner
from .protocol import AUDIO_IN, VIDEO_IN, unpack
from .vision.buffer import VisualBuffer

log = logging.getLogger("rtmm.session")
_CHANGE_Q = re.compile(r"chang|differen|before|moved|happen|compare")


def _norm(t: str) -> str:
    return " ".join(t.lower().split())


class Outbox:
    """Serialises writes to the socket; control messages go out immediately."""

    def __init__(self, ws):
        self.ws = ws
        self.lock = asyncio.Lock()
        self.closed = False

    async def send_bytes(self, b: bytes) -> None:
        if self.closed:
            return
        async with self.lock:
            await self.ws.send_bytes(b)

    async def send_json(self, obj: dict) -> None:
        if self.closed:
            return
        async with self.lock:
            await self.ws.send_str(json.dumps(obj))


class Session:
    _ids = 0

    def __init__(self, ws, cfg: Config, models):
        Session._ids += 1
        self.sid = f"s{int(time.time())}-{Session._ids}"
        self.cfg, self.models = cfg, models
        self._base_cfg = cfg
        self.out = Outbox(ws)
        self.bus = EventBus()
        self.audio_q: asyncio.Queue = asyncio.Queue(maxsize=500)
        self.video_q: asyncio.Queue = asyncio.Queue(maxsize=cfg.video_queue_max)
        self.audio_pool = ThreadPoolExecutor(1, thread_name_prefix=f"audio-{self.sid}")
        self.vision_pool = ThreadPoolExecutor(1, thread_name_prefix=f"vision-{self.sid}")
        ep = Endpointer(cfg.vad_threshold, cfg.vad_neg_threshold, cfg.vad_onset_windows,
                        cfg.min_utterance_ms, cfg.endpoint_fast_ms, cfg.endpoint_slow_ms,
                        cfg.speculative_ms)
        self.frontend = AudioFrontend(models.new_vad(), models.new_asr(), ep)
        self.vision = VisualBuffer(cfg)
        self.llm = models.new_llm()
        self.real_vlm = not getattr(self.llm, "name", "").startswith("mock")
        self.can_prewarm = cfg.prewarm and getattr(self.llm, "supports_prewarm", False)
        self.history: list[dict] = []
        self.runner: TurnRunner | None = None
        self.turn_id = 0
        self.traces: list[dict] = []
        self.pending_trace: dict | None = None
        self.bargeins: list[dict] = []
        self.counters = {"spec_started": 0, "spec_hit": 0, "spec_miss": 0, "spec_cancel": 0,
                         "turns": 0, "bargeins": 0, "discards": 0, "late_continuations": 0}
        self.carry_text = ""          # words of a turn the user kept talking over before playback
        self.carry_trace: dict | None = None
        self._tasks: list[asyncio.Task] = []
        # every event is mirrored to the client UI
        self.bus.subscribe("*", self._mirror)
        self.bus.subscribe("first_audio", self._on_first_audio)

    async def _on_first_audio(self, ev) -> None:
        # the strict-but-fast barge-in rule only applies while agent audio is audible
        if self.runner is not None and ev.data.get("turn_id") == self.runner.id:
            self._set_speaking(True)

    async def _mirror(self, ev) -> None:
        if ev.type in ("first_audio",):
            return
        await self.out.send_json(ev.to_json())

    # ------------------------------------------------------------------ lifecycle
    def start(self) -> None:
        self._tasks = [asyncio.create_task(self._audio_worker(), name="audio"),
                       asyncio.create_task(self._video_worker(), name="video")]

    async def close(self) -> None:
        self.out.closed = True
        if self.runner:
            self.runner.cancel()
        for t in self._tasks:
            t.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        self.audio_pool.shutdown(wait=False)
        self.vision_pool.shutdown(wait=False)
        self._dump()

    def _dump(self) -> None:
        d = Path(self.cfg.metrics_dir)
        d.mkdir(parents=True, exist_ok=True)
        with open(d / f"{self.sid}.json", "w") as f:
            json.dump({"session": self.sid, "turns": self.traces, "bargeins": self.bargeins,
                       "counters": self.counters, "vision": self.vision.stats.to_dict(),
                       "audio": {"gaps": self.frontend.gaps, "windows": self.frontend.windows,
                                 "vad_ms_per_window": self.frontend.vad_ms_total / max(1, self.frontend.windows)}},
                      f, indent=1)

    def summary(self) -> dict:
        return {"counters": self.counters, "vision": self.vision.stats.to_dict(),
                "turns": self.traces, "bargeins": self.bargeins}

    # ------------------------------------------------------------------ ingress
    def on_binary(self, data: bytes) -> None:
        recv = now_ms()
        pkt = unpack(data)
        if pkt.kind == AUDIO_IN:
            try:
                self.audio_q.put_nowait((pkt, recv))
            except asyncio.QueueFull:
                log.warning("audio queue overflow")       # should never happen: audio is tiny
        elif pkt.kind == VIDEO_IN:
            if self.video_q.full():                      # latest-wins backpressure
                self.video_q.get_nowait()
                self.vision.stats.frames_dropped += 1
            self.video_q.put_nowait(pkt)

    async def on_text(self, msg: dict) -> None:
        t = msg.get("type")
        if t == "ping":
            await self.out.send_json({"type": "pong", "client_ts": msg.get("ts"), "server_ts": now_ms()})
        elif t == "client_metrics":
            for tr in self.traces:
                if tr.get("turn_id") == msg.get("turn_id"):
                    tr.setdefault("client", {}).update(msg.get("metrics", {}))
            for b in self.bargeins:
                if b.get("turn_id") == msg.get("turn_id") and "bargein" in msg.get("metrics", {}):
                    b.setdefault("client", {}).update(msg["metrics"]["bargein"])
        elif t == "reset":
            self.history.clear()
        elif t == "config" and "echo_guard" in msg:
            # open speakers: the agent's voice leaks into the mic, so barge-in needs
            # 2 windows at p>=0.7 instead of 1 window at p>=0.5 (see echo benchmarks)
            if msg["echo_guard"]:
                self.cfg = replace(self.cfg, bargein_onset_windows=2, bargein_threshold=0.7)
            else:
                self.cfg = replace(self.cfg, bargein_onset_windows=self._base_cfg.bargein_onset_windows,
                                   bargein_threshold=self._base_cfg.bargein_threshold)
        elif t == "text_query" and (msg.get("text") or "").strip():
            await self._text_turn(msg["text"].strip(), msg.get("ts"))

    async def _audio_worker(self) -> None:
        loop = asyncio.get_running_loop()
        while True:
            pkt, recv = await self.audio_q.get()
            evs = await loop.run_in_executor(self.audio_pool, self.frontend.process,
                                             pkt.payload, pkt.seq, pkt.ts_ms, recv)
            for e in evs:
                try:
                    await self.on_frontend(e)
                except Exception:
                    log.exception("handler failed for %s", e.kind)

    async def _video_worker(self) -> None:
        loop = asyncio.get_running_loop()
        while True:
            pkt = await self.video_q.get()
            try:
                kf = await loop.run_in_executor(self.vision_pool, self.vision.ingest, pkt.payload, pkt.ts_ms)
            except ValueError:
                continue
            if kf is not None:
                if self.frontend.ep.in_speech:
                    self._prewarm()
                await self.bus.publish("keyframe", reason=kf.reason, client_ts=kf.ts_ms,
                                       summary=kf.facts["summary"], score=round(kf.score, 3),
                                       tokens=kf.tokens, stats=self.vision.stats.to_dict())

    # ------------------------------------------------------------------ VLM prefix warming
    def _history_slice(self) -> list[dict]:
        return self.history[-2 * self.cfg.history_turns:]

    def _max_images(self, text: str = "") -> int:
        """A real VLM pays for every image it reads; send one (the newest) unless the
        question is about change. Must match between prewarm and turn, or the warmed
        prefix is useless."""
        if self.real_vlm and not _CHANGE_Q.search(text):
            return 1
        return self.cfg.max_images_per_turn

    def _prewarm(self) -> None:
        """Prefill system prompt + history + current keyframe(s) while the user talks,
        so at end of turn only the question's tokens remain (local VLMs)."""
        if not self.can_prewarm:
            return
        sel = self.vision.select_for_turn(self._max_images())
        if sel["images"]:
            self.llm.prewarm(TurnInput("", sel["images"], [], self._history_slice()))

    # ------------------------------------------------------------------ turn state machine
    def _agent_active(self) -> bool:
        r = self.runner
        return r is not None and r.gate.is_set() and not r.done.is_set()

    def _set_speaking(self, on: bool) -> None:
        c = self.cfg
        self.frontend.set_agent_speaking(on and c.bargein_enabled, c.bargein_threshold,
                                         c.bargein_onset_windows, c.vad_threshold, c.vad_onset_windows)

    async def on_frontend(self, e: FrontendEvent) -> None:
        if e.kind == "onset":
            r = self.runner
            just_ended = r is not None and now_ms() - r.trace.get("eou_detected", 0) <= self.cfg.continuation_ms
            if self._agent_active() and r.play_t0 is None and r.trace.get("mode") != "text" and just_ended:
                # the user resumed before any audio played: they had not finished.
                # Drop the pending answer and merge their next words into one turn.
                self.carry_text = (self.carry_text + " " + r.input.text).strip()
                r.cancel()
                self.counters["late_continuations"] += 1
                await self.bus.publish("turn_cancelled", turn_id=r.id, reason="user_continued")
            elif self._agent_active() and r.play_t0 is not None and self.cfg.bargein_enabled:
                await self._barge_in(e)
            # speech while the agent is still thinking (no audio yet, past the continuation
            # window): let the pending answer continue; if this becomes a new question,
            # its end of turn replaces the pending one
            self._prewarm()
            await self.bus.publish("speech_start", client_ts=e.client_ms, stream_ms=e.stream_ms)
        elif e.kind == "partial":
            await self.bus.publish("transcript_partial", text=e.text)
        elif e.kind == "speculative":
            if self.cfg.speculative_ms > 0 and e.text and not self._agent_active():
                self.counters["spec_started"] += 1
                await self._start_turn(self._merged(e.text), e, speculative=True)
        elif e.kind == "resume":
            r = self.runner
            if r and not r.gate.is_set():
                r.cancel()
                self.counters["spec_cancel"] += 1
                self.runner = None
        elif e.kind == "discard":
            self.counters["discards"] += 1
            r = self.runner
            if r and not r.gate.is_set():
                r.cancel()
                self.runner = None
            if self.carry_text:
                # the "continuation" was only a blip: answer the original question after all
                text, self.carry_text = self.carry_text, ""
                await self._commit_turn(text, e, await self._start_turn(text, e, speculative=False), now_ms())
        elif e.kind == "eou":
            await self._on_eou(e)

    def _merged(self, text: str) -> str:
        return (self.carry_text + " " + text).strip() if self.carry_text else text

    async def _on_eou(self, e: FrontendEvent) -> None:
        detected = now_ms()
        text = self._merged(e.text) if e.text else ""
        self.carry_text = ""
        await self.bus.publish("transcript_final", text=text, speech_ms=e.extra.get("speech_ms"))
        r = self.runner
        if not text:
            if r and not r.gate.is_set():
                r.cancel()
                self.runner = None
            return
        if r and not r.gate.is_set() and _norm(r.input.text) == _norm(text):
            self.counters["spec_hit"] += 1
            r.trace["spec_hit"] = True
        else:
            if r and not r.gate.is_set():
                self.counters["spec_miss"] += 1
                r.cancel()
            r = await self._start_turn(text, e, speculative=False)
        await self._commit_turn(text, e, r, detected)

    async def _commit_turn(self, text: str, e: FrontendEvent, r: TurnRunner, detected: float) -> None:
        r.trace.update(eou_detected=detected, speech_end_server=e.server_ms, speech_end_client=e.client_ms,
                       asr_finalize_ms=round(e.extra.get("asr_finalize_ms", 0), 2),
                       endpoint_silence_ms=e.extra.get("silence_ms"), transcript=text)
        r.release()
        asyncio.create_task(self._finish(r))

    async def _start_turn(self, text: str, e: FrontendEvent, speculative: bool) -> TurnRunner:
        old = self.runner
        if old and not old.done.is_set():
            if old.play_t0 is not None:
                # an answer that started playing while the user was already talking (no
                # new onset, so no barge-in fired): flush it client-side and keep only
                # what was heard, exactly as a barge-in would
                await self.out.send_json({"type": "interrupt", "turn_id": old.id, "ts_ms": now_ms(),
                                          "reason": "superseded"})
                self.history += [{"role": "user", "content": old.input.text},
                                 {"role": "assistant",
                                  "content": (old.heard_text() + " [interrupted by user]").strip()}]
            old.cancel()
        self.turn_id += 1
        trace = {"turn_id": self.turn_id, "speculative": speculative, "spec_hit": False,
                 "turn_start": now_ms(), "text_at_start": text, "llm": getattr(self.llm, "name", "?")}
        loop = asyncio.get_running_loop()
        t0 = time.perf_counter()
        # with a warmed VLM prefix, only promote the newest raw frame on a real change,
        # otherwise the cached image prefix would be thrown away for a few pixels
        await loop.run_in_executor(self.vision_pool, self.vision.refresh_for_query, self.can_prewarm)
        sel = self.vision.select_for_turn(self._max_images(text), notes=not self.real_vlm)
        trace["vision_select_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        trace["image_tokens"] = sel["tokens"]
        trace["images"] = [{"ts": k.ts_ms, "reason": k.reason, "summary": k.facts["summary"]}
                           for k in sel["images"]]
        ti = TurnInput(text, sel["images"], sel["memory"], self._history_slice())
        self.runner = TurnRunner(self.turn_id, ti, self.llm, self.models.tts, self.models.tts_pool,
                                 self.out, self.bus, self.cfg, trace).start()
        await self.bus.publish("turn_start", turn_id=self.turn_id, speculative=speculative, text=text,
                               images=[{"b64": k.b64, "summary": k.facts["summary"], "reason": k.reason}
                                       for k in sel["images"]], image_tokens=sel["tokens"])
        return self.runner

    async def _finish(self, r: TurnRunner) -> None:
        await r.done.wait()
        tr = r.trace
        if not r.cancelled:
            self.history += [{"role": "user", "content": r.input.text},
                             {"role": "assistant", "content": r.text.strip()}]
            self.counters["turns"] += 1
        if "first_audio_sent" in tr and "speech_end_server" in tr:
            tr["ttfab_server_ms"] = round(tr["first_audio_sent"] - tr["speech_end_server"], 1)
            tr["breakdown_ms"] = _breakdown(tr)
        tr["response"] = r.text.strip()
        tr["cancelled"] = r.cancelled
        if tr.get("released"):
            vlm = (tr["llm_first_token"] - tr["llm_start"]) if "llm_first_token" in tr and "llm_start" in tr else None
            log.info("turn %s %r | ttfab_srv=%s ms | vlm_first_token=%s ms | tts=%s ms | images=%d | %s",
                     tr["turn_id"], tr.get("transcript") or r.input.text, tr.get("ttfab_server_ms"),
                     None if vlm is None else round(vlm), round(tr["first_tts_ms"]) if "first_tts_ms" in tr else None,
                     len(tr.get("images", [])), "cancelled" if r.cancelled else "ok")
        if tr.get("released"):
            self.traces.append(tr)
            await self.bus.publish("turn_metrics", **{k: v for k, v in tr.items() if k != "images"})
        if self.runner is r:
            self._set_speaking(False)

    async def _text_turn(self, text: str, client_ts: float | None) -> None:
        """Typed question: same VLM/TTS pipeline, no VAD. Interrupts the agent if it is talking."""
        received = now_ms()
        r = self.runner
        if r is not None and not r.done.is_set():
            if r.gate.is_set():
                await self.out.send_json({"type": "interrupt", "turn_id": r.id, "ts_ms": received,
                                          "reason": "text"})
                self.history += [{"role": "user", "content": r.input.text},
                                 {"role": "assistant", "content": (r.heard_text() + " [interrupted by user]").strip()}]
            r.cancel()
        await self.bus.publish("transcript_final", text=text, mode="text")
        r = await self._start_turn(text, None, speculative=False)
        r.trace.update(mode="text", eou_detected=received, speech_end_server=received,
                       speech_end_client=client_ts, transcript=text)
        r.release()
        asyncio.create_task(self._finish(r))

    async def _barge_in(self, e: FrontendEvent) -> None:
        detected = now_ms()
        r = self.runner
        # 1. tell the client first: it flushes its playout buffer immediately
        await self.out.send_json({"type": "interrupt", "turn_id": r.id, "ts_ms": detected,
                                  "onset_client_ts": e.client_ms})
        # 2. cancel VLM + TTS + sender
        heard = r.heard_text()
        r.cancel()
        done = now_ms()
        self.counters["bargeins"] += 1
        # 3. keep only what the user actually heard in the conversation history
        self.history += [{"role": "user", "content": r.input.text},
                         {"role": "assistant", "content": (heard + " [interrupted by user]").strip()}]
        rec = {"turn_id": r.id, "speech_onset_server": e.server_ms, "speech_onset_client": e.client_ms,
               "detected": detected, "cancelled": done,
               "detect_ms": round(detected - e.server_ms, 1),
               "cancel_ms": round(done - e.server_ms, 1), "heard": heard}
        self.bargeins.append(rec)
        self._set_speaking(False)
        await self.bus.publish("barge_in", **rec)


def _breakdown(t: dict) -> dict:
    se = t["speech_end_server"]
    b = {"endpoint_wait": t["eou_detected"] - se}
    if t.get("spec_hit"):
        b["spec_lead"] = t["eou_detected"] - t["turn_start"]
    for k in ("llm_first_token", "first_chunk_ready", "first_tts_done", "first_audio_sent"):
        if k in t:
            b[k + "_rel_eou"] = t[k] - t["eou_detected"]
    return {k: round(v, 1) for k, v in b.items()}
