"""Voice activity detection + endpointing.

* `SileroVAD`  - Silero VAD (ONNX, 512-sample / 32 ms windows @16 kHz), run directly
                 with onnxruntime (no torch dependency).
* `EnergyVAD`  - adaptive-noise-floor energy detector; baseline for the VAD eval.
* `Endpointer` - pure state machine on top of per-window speech probabilities.
                 Emits onset / speculative-pause / resume / end-of-utterance.
                 Uses *adaptive* endpointing: a short silence timeout when the
                 running transcript looks syntactically complete, a longer one
                 when it ends in a continuation word ("and", "the", "um" ...).
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

WINDOW = 512           # samples @16 kHz
WINDOW_MS = 32.0


class SileroVAD:
    def __init__(self, model_path: str | Path, threads: int = 1):
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        self._sess = ort.InferenceSession(str(model_path), sess_options=so,
                                          providers=["CPUExecutionProvider"])
        self.reset()

    def reset(self) -> None:
        self._h = np.zeros((2, 1, 64), np.float32)
        self._c = np.zeros((2, 1, 64), np.float32)

    def __call__(self, window: np.ndarray) -> float:
        prob, self._h, self._c = self._sess.run(
            None, {"x": window.reshape(1, WINDOW).astype(np.float32), "h": self._h, "c": self._c})
        return float(prob[0, 0])


class EnergyVAD:
    """Log-energy vs. a slowly adapting noise floor, mapped to a pseudo-probability."""

    def __init__(self, margin_db: float = 9.0):
        self.margin = margin_db
        self.reset()

    def reset(self) -> None:
        self.floor = -60.0

    def __call__(self, window: np.ndarray) -> float:
        e = 10 * np.log10(float(np.mean(window.astype(np.float64) ** 2)) + 1e-10)
        # floor tracks quickly downward, slowly upward
        self.floor = e if e < self.floor else 0.995 * self.floor + 0.005 * e
        return float(1 / (1 + np.exp(-(e - self.floor - self.margin) / 2.0)))


# Words after which a speaker is very likely to continue.
CONTINUATION = {
    "and", "or", "but", "so", "because", "the", "a", "an", "of", "to", "with", "in",
    "on", "at", "for", "from", "is", "are", "was", "my", "your", "this", "that",
    "um", "uh", "er", "like", "if", "what", "which", "how", "where", "when", "can",
    "could", "would", "do", "does", "it's", "about", "some", "any", "very", "really",
}


def looks_complete(text: str) -> bool:
    words = re.sub(r"[^\w\s']", " ", text.lower()).split()   # Whisper adds punctuation
    # "are there", "what changed", "stop it" end a turn; "what is the" does not
    return len(words) >= 2 and words[-1] not in CONTINUATION


@dataclass
class EndpointEvent:
    kind: str            # onset | speculative | resume | eou | discard
    t_ms: float          # stream time (ms since session audio start) the event refers to
    speech_ms: float = 0.0
    silence_ms: float = 0.0


class Endpointer:
    def __init__(self, threshold=0.5, neg_threshold=0.35, onset_windows=2,
                 min_utterance_ms=200, fast_ms=160, slow_ms=480, speculative_ms=96):
        self.thr, self.neg = threshold, neg_threshold
        self.onset_n = onset_windows
        self.min_utt = min_utterance_ms
        self.fast, self.slow, self.spec = fast_ms, slow_ms, speculative_ms
        self.reset()

    def reset(self) -> None:
        self.in_speech = False
        self.run = 0                 # consecutive speech windows while silent
        self.silence = 0.0
        self.speech_start_ms = 0.0
        self.last_voiced_end_ms = 0.0
        self.spec_fired = False

    def set_threshold(self, thr: float, onset_windows: int) -> None:
        self.thr, self.onset_n = thr, onset_windows

    def step(self, prob: float, t_ms: float, transcript: str = "") -> list[EndpointEvent]:
        """Feed one 32 ms window starting at stream time t_ms."""
        ev: list[EndpointEvent] = []
        if not self.in_speech:
            self.run = self.run + 1 if prob >= self.thr else 0
            if self.run >= self.onset_n:
                self.in_speech = True
                self.speech_start_ms = t_ms - (self.run - 1) * WINDOW_MS
                self.silence, self.spec_fired = 0.0, False
                self.last_voiced_end_ms = t_ms + WINDOW_MS
                ev.append(EndpointEvent("onset", self.speech_start_ms))
                self.run = 0
            return ev

        if prob < self.neg:
            self.silence += WINDOW_MS
        else:
            if self.spec_fired and self.silence > 0:
                ev.append(EndpointEvent("resume", t_ms))
                self.spec_fired = False
            self.silence = 0.0
            self.last_voiced_end_ms = t_ms + WINDOW_MS

        speech_ms = self.last_voiced_end_ms - self.speech_start_ms
        if self.silence >= self.spec and not self.spec_fired and speech_ms >= self.min_utt:
            self.spec_fired = True
            ev.append(EndpointEvent("speculative", self.last_voiced_end_ms, speech_ms, self.silence))

        need = self.fast if looks_complete(transcript) else self.slow
        if self.silence >= need:
            kind = "eou" if speech_ms >= self.min_utt else "discard"
            ev.append(EndpointEvent(kind, self.last_voiced_end_ms, speech_ms, self.silence))
            self.in_speech = False
            self.run = 0
            self.silence = 0.0
            self.spec_fired = False
        return ev
