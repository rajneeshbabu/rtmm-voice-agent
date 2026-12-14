"""Factory for model backends (loaded once per process, warmed up at start)."""
from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .config import MODELS, Config

log = logging.getLogger("rtmm.models")

ASR_DIR = MODELS / "sherpa-onnx-streaming-zipformer-en-2023-06-26"
TTS_DIR = MODELS / "vits-piper-en_US-amy-low"
VAD_PATH = MODELS / "silero_vad.onnx"


class Models:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        # one TTS worker: the VITS session is not shared across threads
        self.tts_pool = ThreadPoolExecutor(1, thread_name_prefix="tts")
        if cfg.tts_backend == "sherpa":
            from .tts.engines import SherpaTTS
            self.tts = SherpaTTS(TTS_DIR, cfg.tts_threads)
        else:
            from .tts.engines import MockTTS
            self.tts = MockTTS(cfg.audio_out_rate)
        self.vlm = None          # shared real VLM client (one per process)
        if cfg.llm_backend == "ollama":
            from .llm.ollama import OllamaVLM
            self.vlm = OllamaVLM(cfg.ollama_url, cfg.ollama_model, cfg.ollama_keep_alive,
                                 cfg.ollama_num_ctx, cfg.vlm_max_tokens)
        elif cfg.llm_backend == "gemini":
            from .llm.openai_compat import OpenAICompatVLM
            self.vlm = OpenAICompatVLM("https://generativelanguage.googleapis.com/v1beta/openai/",
                                       cfg.gemini_model, cfg.gemini_api_key, cfg.vlm_max_tokens,
                                       cfg.gemini_reasoning_effort)
        elif cfg.llm_backend == "openai":
            from .llm.openai_compat import OpenAICompatVLM
            self.vlm = OpenAICompatVLM(cfg.openai_base_url, cfg.openai_model, cfg.openai_api_key,
                                       cfg.vlm_max_tokens, cfg.openai_reasoning_effort, cfg.openai_prewarm)
        self.whisper = None
        if cfg.asr_backend == "whisper":
            from .audio.whisper_asr import load_whisper
            self.whisper = load_whisper(cfg.whisper_model, cfg.whisper_device, cfg.whisper_compute_type)
        self.warmup()

    def warmup(self) -> None:
        # first ONNX run allocates arenas; keep that off the first user turn
        self.tts.synth("Ready.")
        v = self.new_vad()
        v(np.zeros(512, np.float32))
        a = self.new_asr()
        a.accept(np.zeros(1600, np.float32))
        log.info("models warm: tts=%s asr=%s vad=%s llm=%s", self.cfg.tts_backend,
                 self.cfg.asr_backend, self.cfg.vad_backend, self.cfg.llm_backend)

    def new_vad(self):
        if self.cfg.vad_backend == "silero":
            from .audio.vad import SileroVAD
            return SileroVAD(VAD_PATH)
        from .audio.vad import EnergyVAD
        return EnergyVAD()

    def new_asr(self):
        if self.cfg.asr_backend in ("sherpa", "whisper"):
            from .audio.asr import SherpaStreamingASR
            streaming = SherpaStreamingASR(ASR_DIR, self.cfg.asr_threads)
            if self.whisper is None:
                return streaming
            from .audio.whisper_asr import HybridASR
            return HybridASR(streaming, self.whisper)
        from .audio.asr import MockASR
        return MockASR()

    async def async_warmup(self) -> None:
        """Load / connect the real VLM before the first user turn."""
        if self.vlm is not None and hasattr(self.vlm, "warmup"):
            try:
                await self.vlm.warmup()
            except Exception as e:
                log.warning("VLM warm-up failed (%r) - is the server running / key set?", e)

    def new_llm(self):
        if self.vlm is not None:
            return self.vlm
        from .llm.mock import GroundedMockVLM
        return GroundedMockVLM(self.cfg.mock_ttft_ms, self.cfg.mock_tok_per_s)
