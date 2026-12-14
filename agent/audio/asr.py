"""Streaming ASR.

`SherpaStreamingASR` wraps a k2/sherpa-onnx streaming Zipformer transducer
(default: zipformer-en-2023-06-26, int8, 1 thread). Audio is decoded incrementally
while the user talks; finalisation only has to flush the model's look-ahead.

Speculative finalisation: the front-end calls `finalize()` at the first short
pause (~64 ms of silence) instead of at the end-of-utterance decision. If the user
keeps talking, `rebuild()` re-decodes the buffered utterance into a fresh stream
(the model is ~20x faster than real time, so a 3 s utterance costs ~100 ms on the
audio thread, off the critical path). Net effect: at end-of-utterance the final
transcript is usually already available - zero ASR cost on the TTFAB path - and
the adaptive endpointer sees the complete last word.
"""
from __future__ import annotations

import threading
from pathlib import Path

import numpy as np

_shared = {}
_lock = threading.Lock()
TAIL_PAD_S = 0.66  # flushes the encoder look-ahead (chunk-16 model)


def _pick(d: Path, pattern: str) -> str:
    c = sorted(d.glob(pattern))
    if not c:
        raise FileNotFoundError(f"{pattern} in {d}")
    return str(c[0])


def _recognizer(model_dir: Path, threads: int):
    import sherpa_onnx

    key = (str(model_dir), threads)
    with _lock:
        if key not in _shared:
            d = model_dir
            _shared[key] = sherpa_onnx.OnlineRecognizer.from_transducer(
                tokens=str(d / "tokens.txt"),
                encoder=_pick(d, "encoder*int8.onnx"),
                decoder=_pick(d, "decoder*[0-9].onnx"),
                joiner=_pick(d, "joiner*int8.onnx"),
                num_threads=threads, sample_rate=16000, feature_dim=80,
                decoding_method="greedy_search", enable_endpoint_detection=False)
        return _shared[key]


class SherpaStreamingASR:
    SR = 16000

    def __init__(self, model_dir: str | Path, threads: int = 1):
        self.rec = _recognizer(Path(model_dir), threads)
        self.stream = self.rec.create_stream()

    def accept(self, pcm: np.ndarray) -> None:
        self.stream.accept_waveform(self.SR, pcm)
        while self.rec.is_ready(self.stream):
            self.rec.decode_stream(self.stream)

    def partial(self) -> str:
        return self.rec.get_result(self.stream).strip().lower()

    def finalize(self) -> str:
        self.stream.accept_waveform(self.SR, np.zeros(int(TAIL_PAD_S * self.SR), np.float32))
        self.stream.input_finished()
        while self.rec.is_ready(self.stream):
            self.rec.decode_stream(self.stream)
        return self.partial()

    def rebuild(self, audio: np.ndarray) -> None:
        self.reset()
        self.accept(audio)

    def reset(self) -> None:
        self.stream = self.rec.create_stream()


class MockASR:
    """Returns a scripted transcript (unit tests / ASR-less runs)."""

    def __init__(self, script: list[str] | None = None):
        self.script = list(script or [])

    def accept(self, pcm: np.ndarray) -> None:
        pass

    def partial(self) -> str:
        return self.script[0] if self.script else ""

    def finalize(self) -> str:
        return self.script[0] if self.script else ""

    def rebuild(self, audio: np.ndarray) -> None:
        pass

    def reset(self) -> None:
        pass

    def consume(self) -> None:
        if self.script:
            self.script.pop(0)
