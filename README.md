# Real-Time Multimodal Voice Agent

**Author:** Rajneesh Babu, MTech, Computational and Data Sciences, IISc Bengaluru · **Report:** [`REPORT.pdf`](REPORT.pdf) · **Code:** https://github.com/rajneeshbabu/rtmm-voice-agent/tree/main

A streaming video + voice assistant. You talk to it while your webcam is on; it watches the video continuously, understands your question, looks at the right camera frames with a vision-language model (VLM), and **starts speaking its answer about 0.3–0.4 s after you stop talking**. Talk over it and it stops mid-sentence (barge-in).

Everything runs on your own hardware: one NVIDIA GPU for the vision model and speech recognition, the CPU for voice activity detection and speech synthesis, and a browser page as the client. All models are pretrained and downloaded once; **nothing is trained**, and starting the agent runs no tests or benchmarks.

```bash
./run.sh                                                    # on the GPU machine
./run.sh --remote user@server:/path/to/rtmm-voice-agent     # or from your laptop: also opens the browser
```

![Architecture](figures/architecture.png)

---

## Contents

1. [What it does](#what-it-does)
2. [Results](#results)
3. [Run it](#run-it) (one file: `run.sh`)
4. [Using the agent](#using-the-agent)
5. [How it works](#how-it-works)
6. [Configuration](#configuration)
7. [Repository layout](#repository-layout)
8. [Tests and benchmarks (optional)](#tests-and-benchmarks-optional)
9. [Troubleshooting](#troubleshooting)
10. [Limitations](#limitations)

---

## What it does

The task: build an event-driven streaming multimodal assistant that ingests continuous webcam video and microphone audio, keeps conversational context, streams spoken answers audio chunk by audio chunk, reaches a **Time-To-First-Audio-Byte (TTFAB) under 500 ms** after the user finishes speaking, and cancels generation and playback within **150 ms** when the user interrupts.

| Phase | What was built |
|---|---|
| 1. Streaming ingestion & VAD | Browser streams 16 kHz PCM (20 ms packets) and JPEG frames over one WebSocket with a 13-byte binary header (kind, sequence, timestamp). Silero VAD on 32 ms windows, an adaptive endpointer, packet-gap concealment, latest-wins video backpressure. |
| 2. Visual buffering & token optimisation | A ~1 ms per-frame change gate (1/8-scale DCT decode, colour change + perceptual hash) promotes only meaningful frames to keyframes; a turn sends the freshest view, plus a "before" view only for change questions. About 2% of frames are fully processed. |
| 3. Pipelined streaming inference | Speculative turn start at the first pause; VLM tokens → clause chunker → TTS → paced audio, all overlapping; the camera image is prefilled into the VLM's KV cache while the user is still talking (prefix warming). |
| 4. Barge-in | Speech onset while the agent is audible sends `interrupt` first (the client flushes its buffer and drops that turn's packets), then cancels VLM, TTS and sender tasks; history keeps only what the user actually heard. |

### Model stack (GPU deployment)

| Stage | Model | Runs on |
|---|---|---|
| Vision-language model | **Qwen3-VL-8B-Instruct** (4B on GPUs under 22 GB), served by **vLLM** with prefix caching | GPU |
| Final speech recognition | **Whisper large-v3-turbo** (faster-whisper, fp16) | GPU |
| Live captions + endpointing | Streaming **Zipformer** transducer (sherpa-onnx, int8) | CPU |
| Voice activity detection | **Silero VAD** (onnxruntime) | CPU |
| Speech synthesis | **Piper** VITS voice `en_US-amy-low` (sherpa-onnx) | CPU |

---

## Results

### NVIDIA RTX 4090 (24 GB), real models

Measured with the code in this repository: Qwen3-VL-8B in vLLM and Whisper on the same GPU (20.8 of 24.5 GB in use).

| Metric | Result |
|---|---|
| VLM time to first token | **36–38 ms** with the camera image prefilled while the user talks; 64 ms cold |
| VLM decode speed | ~50 tokens/s |
| Whisper final transcript | ~60 ms for a 2.5 s question |
| TTFAB, scripted spoken sessions (client clock: speech end → first audio) | **291–397 ms** for 8 of 9 turns; 567 ms for a single-word utterance |
| TTFAB, live session with a real webcam and voice (server clock) | 272–478 ms for 10 of 11 answered turns |
| Barge-in (client clock: speech onset → playback flushed) | **33 ms**; 0 stale audio packets |
| Visual-verbal accuracy, scripted questions | all correct ("The circle is red.", "I see three objects.", "The circle is on the left.") |

### Offline evaluations (CPU, real components)

From the [technical report](REPORT.pdf), measured on a 2-core CPU VM. VAD, ASR, TTS, the vision gate, transport and orchestration are real; the VLM's *timing* was simulated there, so those latency figures are not GPU results.

| Requirement | Result |
|---|---|
| VAD precision (Phase 1) | Silero F1 0.90–0.98 across 3 noise types × 30–5 dB SNR (energy baseline drops to 0.43); 0 premature cut-offs, 0 spurious endpoints |
| Visual frame filtering (Phase 2) | 1.9% of frames fully processed, 100% of scene changes captured (mean 8 ms), 0 false keyframes, ~1 ms per frame; ~335 image tokens per turn vs 62,100 for 10 s of raw frames |
| Barge-in (Phase 4) | client p50 72 ms, max 144 ms over 10 scripted interruptions; server cancels all tasks 15 ms (median) after detected onset |
| Speculative pipelining (Phase 3) | p50 TTFAB 457 ms with it, 674 ms without (VLM first token simulated at 180 ms) |

Charts: [`figures/ttfab_by_condition.png`](figures/ttfab_by_condition.png), [`figures/latency_waterfall.png`](figures/latency_waterfall.png), [`figures/vad_f1.png`](figures/vad_f1.png), [`figures/ttft_sweep.png`](figures/ttft_sweep.png). Raw data: [`results/`](results/).

---

## Run it

Everything goes through **one file, `run.sh`**. Only its first run installs anything: two Python virtual environments, ~400 MB of speech models, ~17 GB of VLM weights and 1.6 GB of Whisper (about 30 minutes). Later runs start in about a minute and do not re-download, re-install, re-test or re-train anything.

### Requirements

* **GPU server**: Linux; an NVIDIA GPU with ≥ 16 GB (24 GB recommended) and a driver new enough for the CUDA build vLLM installs (`run.sh` checks this and stops with a clear message if not); Python 3.10+; `curl`, `bzip2`; ~30 GB of disk. `tmux` is recommended.
* **Your laptop**: Chrome (for camera and microphone access) and `ssh`. Headphones are recommended.

### Option A: one command from your laptop (recommended)

Put the project on the server once:

```bash
ssh user@server
git clone https://github.com/rajneeshbabu/rtmm-voice-agent.git /path/with/space/rtmm-voice-agent
exit
```

Then, on your laptop, inside your own clone of the repository:

```bash
./run.sh --remote user@server:/path/with/space/rtmm-voice-agent
```

This logs in (asks for your password at most once and reuses the connection for 8 hours), runs the one-time setup if it has not been done, starts vLLM and the agent on the GPU in a `tmux` session (it keeps running if you disconnect), forwards the agent to `http://localhost:8765` on your laptop and **opens it in your browser**. Running it again while the agent is up just reopens the browser.

Stop the agent and free the GPU:

```bash
./run.sh --remote user@server:/path/with/space/rtmm-voice-agent --stop
```

### Option B: on the GPU machine itself

```bash
cd rtmm-voice-agent
./run.sh                 # foreground; Ctrl+C stops vLLM and the agent
./run.sh --background    # or keep it running in tmux after you log out
./run.sh --stop
```

Then open a tunnel from your laptop and browse to http://localhost:8765:

```bash
ssh -N -L 8765:localhost:8765 user@server     # keep it open
```

### Option C: a Mac or machine without an NVIDIA GPU

`./run.sh` detects that there is no NVIDIA GPU and runs everything locally with [Ollama](https://ollama.com) (Qwen3-VL 2B, CPU speech recognition), then opens the browser. Install Ollama first. Alternatives: `./run_local.sh ollama qwen3-vl:4b-instruct` (better answers, slower) or `GEMINI_API_KEY=... ./run_local.sh gemini` (hosted, adds a network round trip).

### Option D: a SLURM cluster

On the login node run `bash cluster/setup.sh` once, then `sbatch cluster/agent.sbatch` (edit its `#SBATCH` partition and account lines first). The job log prints the exact `ssh -J` tunnel command for your laptop.

### Docker (CPU only, offline mock VLM)

`docker compose up --build` serves the agent on :8765 with a grounded mock VLM, to try the pipeline without a GPU. To use a real VLM server instead, set `RTMM_LLM_BACKEND=openai RTMM_OPENAI_BASE_URL=... RTMM_OPENAI_MODEL=...`.

---

## Using the agent

1. Open the page, press **Start**, and allow camera and microphone.
2. Use headphones. On open speakers tick **On speakers**, so the agent's own voice needs stronger evidence before it counts as an interruption.
3. Talk naturally and pause briefly at the end. Things to try:
   * "What am I holding?", "What colour is my shirt?", "How many fingers am I holding up?"
   * change something in view, then ask "What changed?"
   * interrupt the agent mid-answer with a new question
   * small talk ("thanks", "that's nice"): it replies briefly instead of describing the scene
   * type a question in the text box (same pipeline, no voice needed)
4. The page shows the live transcript, the last and median TTFAB, the barge-in stop time, a per-turn latency breakdown (endpoint, VLM first token, first clause, TTS), the keyframe log and the exact image the VLM saw.

To make a demo video, record the screen together with system audio, so the agent's voice is captured.

---

## How it works

```
 Browser (client/)                                Server (agent/)  — one asyncio Session per socket
 ───────────────────                              ─────────────────────────────────────────────────────
 mic ─AudioWorklet─► 16 kHz PCM, 20 ms ──┐        recv loop ─┬─► audio_q ─► [audio thread] Silero VAD
 cam ─canvas─► JPEG @ N fps (drop if     │  WS              │                ├─ adaptive endpointer
               bufferedAmount > 256 KB)  ├────────►         │                ├─ streaming Zipformer (captions)
                                         │  binary          │                └─ Whisper (final text, GPU)
 playback AudioWorklet ◄── PCM16 ────────┘  + JSON          │                          │ onset / speculative /
   (flush on `interrupt`,                                   │                          ▼ resume / eou events
    drop stale turn_ids)                                    └─► video_q (latest-wins) ─► [vision thread]
                                                                 1/8-scale DCT decode → change gate →
                                                                 keyframe ring (pre-encoded)
                                                                                   │
                         Session state machine ◄───────────────────────────────────┘
                           speculative pause → TurnRunner (gated)        user resumes → cancel
                           end-of-utterance   → open gate / restart       onset while agent audible → BARGE-IN
                                                     │
                         TurnRunner:  VLM stream ─► clause chunker ─► TTS (thread) ─► gate ─► paced sender ─► WS
```

* **Decoupled stages.** Ingestion, inference and rendering communicate only through bounded queues and an event bus ([`agent/events.py`](agent/events.py)). Model inference runs in per-session single-thread executors, so the event loop never blocks and audio order is preserved.
* **Voice activity and endpointing.** Silero VAD scores each 32 ms window. The turn ends after 160 ms of silence when the transcript looks complete, or 480 ms when it ends in a continuation word ("…what colour is the"). Speech that resumes right after the end of a turn, before any agent audio has played, is merged into the same question.
* **Hybrid speech recognition.** The small streaming Zipformer provides live captions and lets the endpointer judge whether a sentence is complete. The text the VLM answers comes from Whisper large-v3-turbo on the GPU, which re-decodes the whole utterance in ~60 ms and is far more robust to accents and room noise. It runs at the speculative pause, so its cost overlaps the endpointing silence. Whisper's typical hallucinations on noise ("Thank you.", "you") are dropped.
* **Speculative pipelining.** At the first 32 ms of silence the transcript is finalised early and the VLM and TTS start, with audio held behind a gate. If end of utterance is confirmed with the same transcript, the gate opens and the first clause is already synthesised; if the user keeps talking, the run is cancelled and the utterance re-decoded.
* **Visual buffer.** Every frame costs ~1 ms (reduced-resolution DCT decode; a colour-change gate robust to sensor noise, flicker and hand-held jitter; a perceptual hash for scene cuts). Only frames that pass the gate are fully decoded, resized to the VLM's patch grid (32 px for Qwen3-VL) and JPEG-encoded, while the user is still talking. A turn gets the freshest view, plus a "before" view only when the question is about change.
* **Prefix warming.** On speech onset and on every new keyframe while the user talks, the session sends the VLM the system prompt, history and current image with an empty question (1 output token). vLLM's prefix cache then holds everything but the question, so at end of turn only the question's few tokens are prefilled: 36 ms instead of 64 ms to the first token on the 4090.
* **Prompting for conversation.** The VLM is told to answer what was actually said, to treat the camera view as context rather than the topic of every message, not to assume that a visible person is the user, to accept corrections, and to ask the user to repeat when the words make no sense. A short note placed after the image reinforces that the image is background; because it comes after the image, the prefilled prefix still matches.
* **Streaming output.** The first chunk is cut at the first clause or 2–4 words so audio starts early; later chunks follow sentence boundaries for natural prosody. Audio is paced ~240 ms ahead of real time, so the server knows what the user has heard and a cancelled turn never leaves seconds of audio buffered.
* **Barge-in.** Speech onset while agent audio is audible sends `interrupt` first (the client flushes its playout buffer and drops packets of that turn), then cancels the VLM, TTS and sender tasks; closing the HTTP stream aborts generation in vLLM. History keeps only the part of the answer the user heard, marked "[interrupted by user]".

Full design discussion and measurements: [`REPORT.pdf`](REPORT.pdf).

### Metric definitions

* **TTFAB (client)**: client clock, from the user's last voiced sample to arrival of the first assistant audio packet. Server-side TTFAB (VAD speech end → first packet sent) is logged too.
* **Barge-in (client)**: client clock, from the first voiced sample of the interruption to receipt of `interrupt`, when the client flushes playback.
* **Visual-verbal accuracy**: share of scripted questions whose spoken answer contains the facts true *at question time*.
* Per-turn traces with stage timestamps are written to `results/traces/<session>.json`.

---

## Configuration

Every field in [`agent/config.py`](agent/config.py) can be overridden with an environment variable `RTMM_<FIELD_NAME>`. `run.sh` picks sensible defaults; the most useful settings:

| Variable | Default | Meaning |
|---|---|---|
| `RTMM_HF_MODEL` | Qwen3-VL-8B (GPU ≥ 22 GB), else 4B | VLM served by vLLM |
| `MAX_MODEL_LEN`, `GPU_UTIL` | 4096 and 0.85 on GPUs under 40 GB | vLLM context length and memory share (leaves room for Whisper) |
| `CUDA_VISIBLE_DEVICES` | 0 | which GPU to use |
| `AGENT_PORT` | 8765, or a free port | agent port on the server |
| `LOCAL_PORT` | 8765 | laptop port used by `--remote` |
| `RTMM_PROBE` | 0 | `1` measures the VLM's cold and warm latency before starting |
| `RTMM_ASR_BACKEND` | `whisper` on GPU | `sherpa` uses only the CPU streaming ASR |
| `RTMM_WHISPER_MODEL` | `large-v3-turbo` | any faster-whisper model name |
| `RTMM_ENDPOINT_FAST_MS` / `RTMM_ENDPOINT_SLOW_MS` | 160 / 480 | silence that ends a turn |
| `RTMM_VAD_NEG_THRESHOLD` | 0.7 | lower it (e.g. 0.4) if the agent cuts you off mid-sentence |
| `RTMM_BARGEIN_THRESHOLD` | 0.5 | raise it (e.g. 0.7) if echo causes false interruptions |
| `RTMM_VLM_MAX_TOKENS` | 80 | maximum answer length |
| `RTMM_HISTORY_TURNS` | 6 | conversation turns kept as context |
| `VLLM_EXTRA_ARGS` | | extra vLLM flags, e.g. `--dtype half` on T4/V100 |

Example: `RTMM_HF_MODEL=Qwen/Qwen3-VL-4B-Instruct CUDA_VISIBLE_DEVICES=1 ./run.sh`.

---

## Repository layout

| Path | What |
|---|---|
| `run.sh` | **the one entry point**: first-run setup, start/stop, remote launch and browser |
| `agent/server.py` | aiohttp app: `/` client, `/ws` media socket, `/health` |
| `agent/session.py` | per-connection orchestrator: turn state machine, speculative turns, barge-in, metrics |
| `agent/protocol.py` | binary media header (kind, seq, timestamp) and turn id on output audio |
| `agent/audio/` | Silero VAD and endpointer, streaming Zipformer ASR, hybrid Whisper ASR |
| `agent/vision/` | keyframe gate, ring buffer, token budgeting; OpenCV scene describer (for the mock VLM) |
| `agent/llm/` | OpenAI-compatible client (vLLM, Gemini, OpenAI), Ollama client, prefix warming, prompt, grounded mock VLM |
| `agent/tts/` | clause chunker; Piper TTS via sherpa-onnx |
| `agent/pipeline/turn.py` | cancellable VLM → chunker → TTS → paced-send pipeline |
| `client/` | browser client: capture and playback AudioWorklets, live metrics, typed questions |
| `cluster/setup.sh` | one-time install, called by `run.sh`: venvs, speech models, VLM and Whisper weights |
| `cluster/agent.sbatch` | starts vLLM and the agent; used by `run.sh`, and a SLURM job script on clusters |
| `run_local.sh` | laptop run with Ollama or Gemini |
| `scripts/download_models.sh` | speech models (resumes interrupted downloads) |
| `bench/` | simulated client, benchmark runner, VAD and vision evaluations, VLM latency probe, charts |
| `tests/` | unit tests and an end-to-end session test |
| `REPORT.pdf` | technical report: what was done and how the task was achieved |
| `figures/` | architecture diagram and charts (`make charts` redraws the charts here) |
| `results/` | benchmark and evaluation data |

---

## Tests and benchmarks (optional)

These are not needed to run the agent, and `run.sh` never runs them. To reproduce the numbers:

```bash
PYTHONPATH=. .venv/bin/python -m pytest -q tests                                       # 23 tests, ~30 s
PYTHONPATH=. .venv/bin/python -m bench.vlm_probe --backend openai --models default      # VLM latency (agent running)
make bench-quick      # one 74 s scripted session: TTFAB, barge-in, accuracy
make bench            # full suite (~16 min)
make eval charts      # VAD and vision evaluations (results/), charts (figures/)
```

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| `PyTorch in .venv-vllm cannot use the GPU` | The NVIDIA driver is older than the CUDA build vLLM installed. Check `nvidia-smi`, then install an older vLLM: `.venv-vllm/bin/pip install "vllm==0.11.*"`. |
| vLLM: `KV cache is needed, which is larger than the available KV cache memory` | Lower `MAX_MODEL_LEN` (4096 is plenty) or use the 4B model: `RTMM_HF_MODEL=Qwen/Qwen3-VL-4B-Instruct ./run.sh`. |
| The GPU is busy with someone else's job | Pick another one: `CUDA_VISIBLE_DEVICES=1 ./run.sh`. |
| `Could not chdir to home directory` (account without a home folder) | Handled: `run.sh` keeps all caches in `.home/` inside the project. |
| Camera or microphone blocked | Open the page as `http://localhost:…` through the tunnel; browsers allow camera and mic only on localhost or HTTPS. |
| The agent interrupts itself | Use headphones, or tick **On speakers**. |
| The agent cuts you off mid-sentence | `RTMM_VAD_NEG_THRESHOLD=0.4`, or a larger `RTMM_ENDPOINT_FAST_MS`. |
| The page stops connecting (remote) | The SSH connection lasts 8 hours; run `./run.sh --remote …` again. |
| Where are the logs? | On the server: `agent.log` (agent), `vllm-local.log` (vLLM), `results/traces/*.json` (per-turn timings). |

---

## Limitations

* Answers are only as good as the VLM. Qwen3-VL-8B is fast but can misjudge fine detail; a larger model needs more GPU memory and adds latency.
* Live captions come from the small CPU streaming model and can look rough while you talk; the final question text (shown in your chat bubble and sent to the VLM) is Whisper's.
* TTS runs on the CPU (~70 ms for the first clause); a GPU or streaming-vocoder TTS would cut that to 10–20 ms.
* WebSocket over TCP was chosen for simplicity and debuggability. For lossy mobile networks, WebRTC (Opus and a jitter buffer) is the next step; the session layer is transport-agnostic.
* Tuned for one session at a time; for many concurrent users, run ASR and TTS as batched services.
