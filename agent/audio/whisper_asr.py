"""Hybrid ASR: streaming Zipformer for live partials, Whisper on the GPU for the final text.

The small streaming Zipformer (CPU) is fast and incremental, which the endpointer and
the live transcript need, but it is trained mostly on US/UK read speech and garbles
accented, conversational speech ("earl boy gigago and buried out here"). The
transcript the VLM answers is the one that matters, so `finalize()` re-decodes the
whole buffered utterance with Whisper large-v3-turbo on the GPU (~60 ms for a 2-3 s
question on an RTX 4090, measured). `finalize()` already runs at the *speculative*
pause, so that cost overlaps the endpointing silence instead of adding to it.

Same interface as SherpaStreamingASR, so AudioFrontend is unchanged.
"""
from __future__ import annotations

import logging
import threading
import time

import numpy as np

log = logging.getLogger("rtmm.whisper")
logging.getLogger("faster_whisper").setLevel(logging.WARNING)   # it logs every utterance at INFO

_shared: dict = {}
_load_lock = threading.Lock()
# Whisper's classic hallucinations on near-silence / noise
_HALLUCINATIONS = {"you", "thank you", "thank you.", "thanks for watching", "thanks for watching!",
                   ".", "uh", "um", "hmm"}


def load_whisper(model: str, device: str, compute_type: str):
    """One Whisper model per process, warmed up (the first CUDA call costs ~1 s)."""
    key = (model, device, compute_type)
    with _load_lock:
        if key not in _shared:
            from faster_whisper import WhisperModel

            t0 = time.perf_counter()
            m = WhisperModel(model, device=device, compute_type=compute_type)
            noise = (np.random.default_rng(0).standard_normal(16000) * 0.01).astype(np.float32)
            list(m.transcribe(noise, language="en", beam_size=1, without_timestamps=True)[0])
            log.info("whisper %s on %s/%s ready in %.1f s", model, device, compute_type,
                     time.perf_counter() - t0)
            _shared[key] = (m, threading.Lock())
        return _shared[key]


class HybridASR:
    SR = 16000

    def __init__(self, streaming, whisper, language: str = "en", beam_size: int = 1):
        self.streaming = streaming                 # SherpaStreamingASR: partials only
        self.model, self.lock = whisper
        self.language, self.beam = language, beam_size
        self.audio: list[np.ndarray] = []
        self.last_ms = 0.0

    def accept(self, pcm: np.ndarray) -> None:
        self.audio.append(pcm)
        self.streaming.accept(pcm)

    def partial(self) -> str:
        return self.streaming.partial()

    def finalize(self) -> str:
        if not self.audio:
            return ""
        x = np.concatenate(self.audio)
        t0 = time.perf_counter()
        try:
            with self.lock:
                segs, _ = self.model.transcribe(
                    x, language=self.language, beam_size=self.beam, without_timestamps=True,
                    condition_on_previous_text=False, vad_filter=False)
                segs = list(segs)
        except Exception as e:                     # never lose the turn: fall back to the streaming text
            log.warning("whisper failed (%r); using streaming transcript", e)
            return self.streaming.finalize()
        self.last_ms = (time.perf_counter() - t0) * 1000
        # drop segments Whisper itself thinks are not speech
        text = " ".join(s.text.strip() for s in segs
                        if not (s.no_speech_prob > 0.6 and s.avg_logprob < -1.0)).strip()
        if text.lower().strip(" .!?") in {h.strip(" .!?") for h in _HALLUCINATIONS}:
            return ""
        return text

    def rebuild(self, audio: np.ndarray) -> None:
        self.reset()
        self.audio = [audio]
        self.streaming.rebuild(audio)

    def reset(self) -> None:
        self.audio = []
        self.streaming.reset()
