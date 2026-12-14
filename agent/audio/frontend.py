"""Audio front-end: PCM16 chunks -> VAD windows -> endpointing + streaming ASR.

Runs synchronously inside a single-thread executor owned by the session, so the
event loop (WebSocket I/O, TTS streaming) is never blocked by model inference
and chunk ordering is preserved.
"""
from __future__ import annotations

from bisect import bisect_right
from collections import deque
from dataclasses import dataclass, field

import time

import numpy as np

from .vad import WINDOW, WINDOW_MS, Endpointer

SR = 16000
PREROLL_MS = 320


@dataclass
class FrontendEvent:
    kind: str                       # onset | speculative | resume | eou | discard | partial
    stream_ms: float
    client_ms: float
    server_ms: float
    text: str = ""
    extra: dict = field(default_factory=dict)


class AudioFrontend:
    def __init__(self, vad, asr, endpointer: Endpointer):
        self.vad, self.asr, self.ep = vad, asr, endpointer
        self._pending = np.zeros(0, np.float32)
        self._samples = 0                     # samples consumed by VAD so far
        self._received = 0                    # samples received (incl. concealment)
        self._preroll: deque[np.ndarray] = deque(maxlen=int(PREROLL_MS / WINDOW_MS))
        self._clock: list[tuple[float, float, float]] = []  # (stream_ms, client_ms, server_ms)
        self._last_seq: int | None = None
        self._last_partial = ""
        self.gaps = 0
        self.vad_ms_total = 0.0
        self.asr_ms_total = 0.0
        self.windows = 0
        self.rebuilds = 0
        self._utt: list[np.ndarray] = []
        self._spec_text: str | None = None

    # ---- clock mapping -------------------------------------------------
    def _map(self, stream_ms: float) -> tuple[float, float]:
        keys = [c[0] for c in self._clock]
        i = max(0, bisect_right(keys, stream_ms) - 1)
        s, c, v = self._clock[i]
        d = stream_ms - s
        return c + d, v + d

    def set_agent_speaking(self, speaking: bool, bargein_thr: float, bargein_n: int,
                           thr: float, n: int) -> None:
        if speaking:
            self.ep.set_threshold(bargein_thr, bargein_n)
        else:
            self.ep.set_threshold(thr, n)

    # ---- main entry ----------------------------------------------------
    def process(self, pcm16: bytes, seq: int, client_ms: float, server_ms: float) -> list[FrontendEvent]:
        x = np.frombuffer(pcm16, dtype="<i2").astype(np.float32) / 32768.0
        if self._last_seq is not None and seq != self._last_seq + 1:
            # packet gap: conceal with silence of the expected size to keep the timeline
            missing = (seq - self._last_seq - 1) & 0xFFFFFFFF
            if 0 < missing < 50:
                self.gaps += missing
                x = np.concatenate([np.zeros(missing * len(x), np.float32), x])
        self._last_seq = seq
        stream_ms = self._received / SR * 1000.0
        self._clock.append((stream_ms, client_ms, server_ms))
        if len(self._clock) > 4000:
            self._clock = self._clock[-2000:]
        self._received += len(x)

        self._pending = np.concatenate([self._pending, x])
        out: list[FrontendEvent] = []
        while len(self._pending) >= WINDOW:
            w, self._pending = self._pending[:WINDOW], self._pending[WINDOW:]
            t_ms = self._samples / SR * 1000.0
            self._samples += WINDOW
            t0 = time.perf_counter()
            prob = self.vad(w)
            t1 = time.perf_counter()
            self.vad_ms_total += (t1 - t0) * 1000
            self.windows += 1

            was_speech = self.ep.in_speech
            if was_speech:
                self._utt.append(w)
                if self._spec_text is None:
                    self.asr.accept(w)
            else:
                self._preroll.append(w)
            evs = self.ep.step(prob, t_ms, self._last_partial)
            for e in evs:
                c, s = self._map(e.t_ms)
                if e.kind == "onset":
                    self.asr.reset()
                    self._utt = list(self._preroll)
                    for p in self._preroll:
                        self.asr.accept(p)
                    self._preroll.clear()
                    self._last_partial, self._spec_text = "", None
                    out.append(FrontendEvent("onset", e.t_ms, c, s, extra={"prob": prob}))
                elif e.kind == "speculative":
                    # speculative finalisation: flush the ASR look-ahead now, not at EOU
                    ta = time.perf_counter()
                    self._spec_text = self.asr.finalize()
                    self._last_partial = self._spec_text
                    self.asr_ms_total += (time.perf_counter() - ta) * 1000
                    out.append(FrontendEvent("speculative", e.t_ms, c, s, self._spec_text,
                                             {"speech_ms": e.speech_ms,
                                              "asr_finalize_ms": (time.perf_counter() - ta) * 1000}))
                elif e.kind == "resume":
                    # user kept talking: re-decode the buffered utterance into a fresh stream
                    ta = time.perf_counter()
                    self.asr.rebuild(np.concatenate(self._utt))
                    self.asr_ms_total += (time.perf_counter() - ta) * 1000
                    self._spec_text = None
                    self.rebuilds += 1
                    out.append(FrontendEvent("resume", e.t_ms, c, s))
                elif e.kind == "eou":
                    ta = time.perf_counter()
                    spec = self._spec_text is not None
                    text = self._spec_text if spec else self.asr.finalize()
                    fin_ms = (time.perf_counter() - ta) * 1000
                    self.asr_ms_total += fin_ms
                    if hasattr(self.asr, "consume"):
                        self.asr.consume()
                    self.asr.reset()
                    out.append(FrontendEvent("eou", e.t_ms, c, s, text,
                                             {"speech_ms": e.speech_ms, "silence_ms": e.silence_ms,
                                              "asr_finalize_ms": fin_ms, "spec_final": spec}))
                    self._last_partial, self._spec_text, self._utt = "", None, []
                elif e.kind == "discard":
                    self.asr.reset()
                    self._last_partial, self._spec_text, self._utt = "", None, []
                    out.append(FrontendEvent("discard", e.t_ms, c, s))
            if was_speech and self.ep.in_speech and self._spec_text is None:
                p = self.asr.partial()
                if p != self._last_partial:
                    self._last_partial = p
                    c, s = self._map(t_ms)
                    out.append(FrontendEvent("partial", t_ms, c, s, p))
        return out
