"""Central configuration. Every field can be overridden with an env var
named RTMM_<FIELD_NAME_UPPER> (e.g. RTMM_LLM_BACKEND=openai)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field, fields
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS = Path(os.environ.get("RTMM_MODELS_DIR", ROOT / "models"))


@dataclass
class Config:
    # ---- transport ----
    host: str = "0.0.0.0"
    port: int = 8765
    audio_in_rate: int = 16000          # client sends PCM16 mono @16 kHz
    audio_out_rate: int = 16000         # TTS output rate (Piper amy-low = 16 kHz)
    out_frame_ms: int = 40              # size of each streamed audio packet
    video_queue_max: int = 2            # latest-wins: older frames dropped under load
    heartbeat_s: float = 5.0

    # ---- VAD / endpointing (Phase 1) ----
    vad_backend: str = "silero"         # silero | energy
    vad_threshold: float = 0.5          # speech prob to enter speech
    vad_neg_threshold: float = 0.7      # prob below this counts as silence (see results/vad_threshold_sweep.json)
    vad_onset_windows: int = 2          # consecutive 32 ms speech windows to confirm onset
    min_utterance_ms: int = 200         # discard blips shorter than this
    endpoint_fast_ms: int = 160         # silence needed when transcript looks complete
    endpoint_slow_ms: int = 480         # silence needed when transcript looks unfinished
    continuation_ms: int = 700         # speech this soon after end of turn = "I wasn't done" (merge)
    speculative_ms: int = 32            # silence after which speculative inference starts

    # ---- Barge-in (Phase 4) ----
    bargein_enabled: bool = True
    bargein_onset_windows: int = 1      # while the agent talks, one 32 ms window at p>=0.5 interrupts
    bargein_threshold: float = 0.5      # raise (e.g. 0.7) if residual echo causes false barge-ins

    # ---- Vision (Phase 2) ----
    thumb_w: int = 80                   # change-detection thumbnail
    thumb_h: int = 48
    change_threshold: float = 0.008     # fraction of thumbnail pixels changed -> new keyframe
    hash_distance: int = 18             # dHash hamming distance: scene-cut trigger
    min_keyframe_gap_ms: int = 250      # debounce
    heartbeat_keyframe_ms: int = 4000   # refresh a keyframe even in a static scene
    keyframe_ring: int = 6              # keyframes held in memory
    max_images_per_turn: int = 2        # images actually sent to the VLM per turn
    vlm_image_side: int = 448           # longest side sent to the VLM
    vlm_patch: int = 28                 # Qwen2-VL style 28 px merged patch -> 1 token

    # ---- Models ----
    asr_backend: str = "sherpa"         # sherpa | whisper (sherpa partials + Whisper final, GPU) | mock
    whisper_model: str = "large-v3-turbo"
    whisper_device: str = "cuda"        # cuda | cpu (cpu is too slow for large models)
    whisper_compute_type: str = "float16"
    llm_backend: str = "mock"           # mock | ollama | gemini | openai (any OpenAI-compatible URL)
    tts_backend: str = "sherpa"         # sherpa | mock
    vlm_max_tokens: int = 80            # spoken answers are short
    prewarm: bool = True                # prefill system+history+images while the user talks
    # Ollama (local, free) - default real backend
    ollama_url: str = "http://localhost:11434"
    ollama_model: str = "qwen3-vl:2b-instruct"
    ollama_keep_alive: str = "30m"
    ollama_num_ctx: int = 4096
    # Gemini (free tier key from aistudio.google.com) via its OpenAI-compatible endpoint
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash-lite"
    gemini_reasoning_effort: str = "low"   # 3.x cannot disable thinking; "none" works on 2.5
    # generic OpenAI-compatible
    openai_base_url: str = "https://api.openai.com/v1"
    openai_model: str = "gpt-4o-mini"
    openai_api_key: str = ""
    openai_reasoning_effort: str = ""
    openai_prewarm: bool = False        # True for your own vLLM/SGLang server (prefix caching on)
    mock_ttft_ms: float = 180.0         # simulated VLM time-to-first-token
    mock_tok_per_s: float = 60.0        # simulated VLM decode speed
    tts_threads: int = 2
    asr_threads: int = 1
    history_turns: int = 6

    # ---- TTS chunking ----
    first_chunk_min_words: int = 2
    first_chunk_max_words: int = 4
    chunk_max_words: int = 18

    # ---- misc ----
    metrics_dir: str = str(ROOT / "results" / "traces")
    log_level: str = "INFO"
    record_audio: bool = False          # dump per-session input/output wav (demo muxing)

    @classmethod
    def from_env(cls, **overrides) -> "Config":
        cfg = cls()
        for f in fields(cls):
            env = os.environ.get(f"RTMM_{f.name.upper()}")
            if env is not None:
                setattr(cfg, f.name, _coerce(env, type(getattr(cfg, f.name))))
        for k, v in overrides.items():
            setattr(cfg, k, v)
        return cfg


def _coerce(v: str, t):
    if t is bool:
        return v.lower() in ("1", "true", "yes", "on")
    return t(v)
