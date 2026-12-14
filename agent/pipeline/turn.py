"""One assistant turn: VLM token stream -> chunker -> TTS -> paced audio out.

Three cooperating tasks connected by a queue, so the stages overlap:

    VLM tokens ──► Chunker ──► text_q ──► TTS (thread) ──► gate ──► paced sender ──► WS

* `gate` lets a *speculative* turn run VLM + TTS before end-of-utterance is
  confirmed; audio is released only when the session opens the gate.
* Audio is paced a little ahead of real time (`LEAD_MS`), so the server always
  knows what the user has actually heard (needed to truncate history on barge-in)
  and a cancelled turn never leaves seconds of audio buffered client-side.
* `cancel()` is synchronous and idempotent: marks the turn dead (late TTS results
  are discarded by turn_id) and cancels all tasks.
"""
from __future__ import annotations

import asyncio
import time

from ..events import now_ms
from ..protocol import AUDIO_OUT, pack
from ..tts.chunker import Chunker
from ..tts.engines import to_pcm16

LEAD_MS = 240.0


class TurnRunner:
    def __init__(self, turn_id, turn_input, llm, tts, tts_pool, outbox, bus, cfg, trace: dict):
        self.id = turn_id
        self.input = turn_input
        self.llm, self.tts, self.pool = llm, tts, tts_pool
        self.out, self.bus, self.cfg = outbox, bus, cfg
        self.trace = trace
        self.gate = asyncio.Event()
        self.cancelled = False
        self.done = asyncio.Event()
        self.text = ""
        self.chunks: list[tuple[str, float, float]] = []   # (text, audio_start_ms, audio_end_ms)
        self.audio_sent_ms = 0.0
        self.play_t0: float | None = None
        self._tasks: list[asyncio.Task] = []
        self._seq = 0

    # ------------------------------------------------------------------
    def start(self) -> "TurnRunner":
        q: asyncio.Queue = asyncio.Queue()
        self._tasks = [asyncio.create_task(self._llm(q), name=f"llm-{self.id}"),
                       asyncio.create_task(self._speak(q), name=f"tts-{self.id}")]
        return self

    def release(self) -> None:
        self.trace.setdefault("released", now_ms())
        self.gate.set()

    @property
    def speaking(self) -> bool:
        return self.play_t0 is not None and not self.done.is_set()

    def heard_text(self) -> str:
        """Text whose audio has (approximately) already been played to the user."""
        if self.play_t0 is None:
            return ""
        played = (time.perf_counter() - self.play_t0) * 1000
        heard = [t for t, s, e in self.chunks if s < played]
        return " ".join(heard)

    def cancel(self) -> None:
        if self.cancelled:
            return
        self.cancelled = True
        for t in self._tasks:
            t.cancel()
        self.done.set()

    # ------------------------------------------------------------------
    async def _llm(self, q: asyncio.Queue) -> None:
        ch = Chunker(self.cfg.first_chunk_min_words, self.cfg.first_chunk_max_words,
                     self.cfg.chunk_max_words)
        try:
            self.trace["llm_start"] = now_ms()
            async for tok in self.llm.stream(self.input):
                if "llm_first_token" not in self.trace:
                    self.trace["llm_first_token"] = now_ms()
                self.text += tok
                for c in ch.push(tok):
                    self.trace.setdefault("first_chunk_ready", now_ms())
                    q.put_nowait(c)
            last = ch.flush()
            if last:
                self.trace.setdefault("first_chunk_ready", now_ms())
                q.put_nowait(last)
            self.trace["llm_done"] = now_ms()
        except Exception as e:  # surfaced to the client, never crashes the session
            if not isinstance(e, asyncio.CancelledError):
                await self.bus.publish("error", where="llm", error=repr(e))
            raise
        finally:
            q.put_nowait(None)

    async def _speak(self, q: asyncio.Queue) -> None:
        loop = asyncio.get_running_loop()
        try:
            while (chunk := await q.get()) is not None:
                t0 = now_ms()
                pcm = await loop.run_in_executor(self.pool, self.tts.synth, chunk)
                if self.cancelled:
                    return
                self.trace.setdefault("first_tts_ms", now_ms() - t0)
                self.trace.setdefault("first_tts_done", now_ms())
                await self.gate.wait()
                dur = len(pcm) / self.tts.sample_rate * 1000
                self.chunks.append((chunk, self.audio_sent_ms, self.audio_sent_ms + dur))
                await self.bus.publish("assistant_chunk", turn_id=self.id, text=chunk)
                await self._send(to_pcm16(pcm))
            # wait for the client to finish playing what was sent
            if self.play_t0 is not None:
                remain = self.audio_sent_ms - (time.perf_counter() - self.play_t0) * 1000
                if remain > 0:
                    await asyncio.sleep(remain / 1000)
            self.trace["playback_end"] = now_ms()
        finally:
            self.done.set()

    async def _send(self, pcm: bytes) -> None:
        frame = int(self.tts.sample_rate * self.cfg.out_frame_ms / 1000) * 2
        for i in range(0, len(pcm), frame):
            if self.cancelled:
                return
            if self.play_t0 is not None:
                ahead = self.audio_sent_ms - (time.perf_counter() - self.play_t0) * 1000
                if ahead > LEAD_MS:
                    await asyncio.sleep((ahead - LEAD_MS) / 1000)
            part = pcm[i:i + frame]
            ts = now_ms()
            await self.out.send_bytes(pack(AUDIO_OUT, self._seq, ts, part, self.id))
            if self.play_t0 is None:
                self.play_t0 = time.perf_counter()
                self.trace["first_audio_sent"] = ts
                await self.bus.publish("first_audio", turn_id=self.id)
            self._seq += 1
            self.audio_sent_ms += len(part) / 2 / self.tts.sample_rate * 1000
