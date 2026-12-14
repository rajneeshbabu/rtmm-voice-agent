"""TTS engines. All return float32 mono at `sample_rate`.

* SherpaTTS - Piper/VITS voice via sherpa-onnx (CPU, ~45 ms for a 3-word clause,
  ~140 ms for a 10-word sentence on 2 cores, measured).
* MockTTS   - synthetic tone with a configurable synthesis delay (unit tests).
"""
from __future__ import annotations

import threading
import time
from pathlib import Path

import numpy as np

_lock = threading.Lock()
_shared = {}


class SherpaTTS:
    def __init__(self, voice_dir: str | Path, threads: int = 2, speed: float = 1.05):
        import sherpa_onnx

        d = Path(voice_dir)
        onnx = next(d.glob("*.onnx"))
        key = (str(d), threads)
        with _lock:
            if key not in _shared:
                cfg = sherpa_onnx.OfflineTtsConfig(
                    model=sherpa_onnx.OfflineTtsModelConfig(
                        vits=sherpa_onnx.OfflineTtsVitsModelConfig(
                            model=str(onnx), tokens=str(d / "tokens.txt"),
                            data_dir=str(d / "espeak-ng-data")),
                        num_threads=threads))
                _shared[key] = sherpa_onnx.OfflineTts(cfg)
        self.tts = _shared[key]
        self.sample_rate = self.tts.sample_rate
        self.speed = speed

    def synth(self, text: str) -> np.ndarray:
        g = self.tts.generate(text, sid=0, speed=self.speed)
        return np.asarray(g.samples, dtype=np.float32)


class MockTTS:
    def __init__(self, sample_rate=16000, ms_per_char=1.5, audio_ms_per_char=60):
        self.sample_rate = sample_rate
        self.cost, self.dur = ms_per_char, audio_ms_per_char

    def synth(self, text: str) -> np.ndarray:
        time.sleep(len(text) * self.cost / 1000)
        n = int(len(text) * self.dur / 1000 * self.sample_rate)
        t = np.arange(n) / self.sample_rate
        return (0.2 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


def to_pcm16(x: np.ndarray) -> bytes:
    return (np.clip(x, -1, 1) * 32767).astype("<i2").tobytes()
