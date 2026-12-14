# Real-time multimodal voice agent: technical report

December 13, 2026

## Summary

The agent answers spoken questions about a live camera feed with a median time to first audio byte (TTFAB) of **457 ms** across 55 benchmarked turns, and **362 ms** with a local vision model whose image prefill is warmed while the user is still talking. It stops talking a median **72 ms** after the user interrupts. All figures are measured on the client clock on a 2-core CPU machine.

| Requirement | Result | Status |
| --- | --- | --- |
| TTFAB < 500 ms after the utterance ends | Default (VLM first token simulated at 180 ms): p50 457 ms, p90 502 ms, 87% of turns under 500 ms. Local VLM + prefix warming (assumed 450/70 ms prefill): p50 362 ms, p90 391 ms, 100% under 500 ms | Met |
| Barge-in cancels generation and playback < 150 ms | p50 72 ms, max 144 ms over 10 interruptions; server cancels all tasks 15 ms after detected onset | Met (10 of 10) |
| Robust transport + precise VAD | Silero F1 0.90 to 0.98 in 12 noise conditions; 0 premature cut-offs; 0 lost or stale packets under 40 ±30 ms jitter | Met |
| Efficient visual filtering with retention | 1.9% of frames fully processed; 100% of scene changes captured, mean 8 ms; 0 false keyframes | Met |
| Visual-verbal accuracy | 100% of scripted questions in every suite, spoken and typed, including questions asked under 1 s after a change | Met |

**What is real.** Silero VAD, a streaming Zipformer ASR (k2/sherpa-onnx), Piper TTS, the OpenCV keyframe gate, the WebSocket transport, the asyncio orchestration and a browser client all run for real.

**What is simulated.** The benchmark machine has no GPU and cannot reach model APIs. The cloud benchmarks therefore use either a grounded stand-in VLM, which computes answers from the frames actually selected but simulates timing (180 ms TTFT, swept 100 to 350 ms), or a fake Ollama server that speaks the real protocol and models a KV prefix cache with assumed timings. The test user is a synthetic voice talking to a synthetic camera scene. The real-model demo runs on the user's own machine: `./run_local.sh` starts the agent with local Qwen3-VL through Ollama and first measures that model's actual cold and warmed first-token time.

Three changes carry the latency. Speculative pipelining starts the VLM and TTS before end of turn is confirmed (674 → 457 ms median). Prefix warming makes a local VLM's first token cost only the question's tokens (705 → 362 ms on the local path). Smarter endpointing stops waiting 480 ms after complete short questions such as "what changed" (p90 530 → 502 ms).

## Architecture

Each stage runs independently and communicates only through bounded queues and an in-process event bus, so a slow stage can delay its own output but never block ingestion.

![Architecture](architecture.png)

- **Ingestion.** The WebSocket receive loop only routes packets. Audio goes to a queue drained by a single-thread executor (VAD, endpointer, ASR), which preserves order and keeps model inference off the event loop. Video goes to a latest-wins queue drained by a separate vision thread.
- **Inference.** Audio events (`onset`, `speculative`, `resume`, `eou`) drive the session's turn state machine. A turn is a `TurnRunner`: three cooperating tasks linked by a queue (VLM stream, clause chunker and TTS, paced sender). It can be started speculatively, released by a gate, and cancelled synchronously.
- **Rendering.** The browser plays audio from an AudioWorklet ring buffer and drops packets of dead turns by id. Every server event is mirrored to the client as JSON for the live UI and to a per-session trace for benchmarking.
- **Backends are pluggable** behind small interfaces: VAD (Silero or energy), ASR (streaming Zipformer or scripted), VLM (OpenAI-compatible or grounded mock), TTS (Piper or tone). All settings can be overridden through `RTMM_*` environment variables.

## Phase 1: streaming ingestion and VAD

Silero VAD with an adaptive endpointer held frame-level F1 between 0.90 and 0.98 in all 12 noise conditions, and never cut a speaker off mid-sentence.

**Transport.** A single WebSocket carries binary media and JSON control. Every media packet has a 13-byte header (kind, sequence number, capture timestamp); assistant audio also carries its turn id. The design choices for robustness:

- Audio is sent in 20 ms PCM16 chunks at 16 kHz. Sequence gaps are concealed with silence, so the VAD timeline never shifts.
- Video uses a latest-wins queue of 2 on the server, and the client skips frames while the socket has more than 256 KB unsent. Video can never delay audio.
- Assistant audio is paced 240 ms ahead of real time. Packets for a cancelled turn are dropped by turn id without a round trip.
- Under 40 ±30 ms one-way jitter with 30 fps video, all 11 turns were answered, no frames were dropped and no stale packets arrived. TTFAB rose by about the added round trip (p50 574 ms).

**VAD and endpointing.** Silero runs on 32 ms windows through onnxruntime (0.6 ms per window). Speech starts after 2 windows at p ≥ 0.5, and silence counts below p 0.7. The endpointer is adaptive: it ends a turn after 160 ms of silence when the running transcript looks complete, and waits 480 ms when it ends in a continuation word ("what color is the…").

VAD evaluation corpus: 15 utterances, 3 of them with a deliberate 350 ms mid-sentence pause, mixed with white noise, fan hum or keyboard clicks. Values are means over the three noise types.

| SNR | Silero precision | Silero recall | Silero F1 | Energy-VAD F1 | Silero turn-end delay (median) |
| --- | --- | --- | --- | --- | --- |
| 30 dB | 0.958 | 0.977 | 0.967 | 0.931 | 140–173 ms |
| 20 dB | 0.932 | 0.981 | 0.956 | 0.877 | 146–205 ms |
| 10 dB | 0.886 | 0.978 | 0.929 | 0.752 | 205–208 ms |
| 5 dB | 0.880 | 0.958 | 0.915 | 0.605 | 143–259 ms |

Across all 12 Silero conditions: 0 premature cut-offs in the 36 paused utterances, 0 spurious endpoints, and 4 of 180 turn ends missed (all at 5–10 dB). The energy baseline missed up to 14 of 15 turn ends at 5 dB.

![VAD F1 by noise and SNR](vad_f1.png)

The silence threshold was chosen from a sweep. Raising it from 0.35 to 0.7 shortened the mean turn-end delay from 384 ms to 185 ms with no cut-offs. At 0.8 it fell to 157 ms but caused 2 cut-offs, so 0.7 is the default.

## Phase 2: dynamic visual buffering

The visual buffer fully processes 1.9% of incoming frames and still captured every scripted scene change, on average 8 ms after it happened.

**Two-tier cost.** Every frame takes the cheap path, about 1 ms: the JPEG is decoded at 1/8 scale straight from its DCT coefficients and compared with the last *keyframe*. The comparison is the share of 80×60 thumbnail pixels whose colour changed, after per-channel gain normalisation (for auto-exposure and flicker) and a 3×3 morphological opening (for sensor noise and 1-pixel hand-held jitter). Only a frame that passes the gate (a real change, debounced 250 ms, or a 4 s heartbeat) takes the expensive path, about 5 ms. That path does the full decode, a resize snapped to the VLM's 28-pixel patch grid (448×336 = 192 tokens), a JPEG re-encode and a short text description. All of it happens while the user is still talking.

**Token budget per turn.** A turn gets the freshest view, promoted from the newest raw frame if the scene changed inside the debounce window. It gets a second "before" image only when the scene changed in the last 8 s, which is what "what changed?" needs. Older keyframes travel as one-line text notes (about 15 tokens instead of about 200). Measured mean: 335 image tokens per turn, against 414 for one full-resolution frame and 62,100 for 10 s of raw frames at 15 fps.

Gate comparison on the same 74 s noisy, flickering, jittering scene (1,110 frames, 4 scripted change times):

| Strategy | Frames fully processed | Changes captured within 400 ms | False keyframes | Answer-time scene accuracy |
| --- | --- | --- | --- | --- |
| Colour-change gate (default) | 1.9% | 100% | 0 | 100% |
| Perceptual-hash gate (dHash, distance ≥ 6) | 7.9% | 100% | 75 | 100% |
| Uniform 1 fps sampling | 6.5% | 25% | 67 | 100% |
| Heartbeat only, no change gate | 1.7% | 25% | 0 | 89% |

The dHash gate was the first design tried. On a smooth, noisy background its adjacent-pixel comparisons flip from noise alone, so it fired on 75 non-events. Uniform sampling processes 3.4× as many frames and still misses most changes by more than 400 ms. Its answers were right only because the query-time refresh rescued them.

## Phase 3: pipelined streaming inference

Median client-measured TTFAB is 457 ms with a 180 ms model, because the VLM and TTS start about 75 ms before the system is sure the user has finished.

**The pipeline.** At the first 32 ms of silence the streaming ASR is finalised early, flushing its look-ahead in about 48 ms, and a turn starts with its audio held behind a gate. The VLM streams tokens into a clause chunker. The first chunk is cut at the first comma or after 4 words; later chunks follow sentence boundaries for natural prosody. Each chunk is synthesised in a worker thread while the previous one plays. When the endpointer confirms end of turn with the same transcript, the gate opens. If the user keeps talking, the turn is cancelled and the buffered utterance is re-decoded. Speculation hit on 100% of the 55 default turns.

![Latency stages of the median turn](latency_waterfall.png)

The whole turn fits under the target only because the work before the dotted line overlaps the endpointing wait. Turning speculation off pushes the median to 674 ms. The endpointer ends a turn after 160 ms of silence once the transcript looks complete (two or more words, not ending in a word like "the" or "and"); it previously also waited 480 ms after complete short questions such as "what changed" or "…are there", which was the slow tail. Fixing that took p90 from 530 to 502 ms.

![TTFAB per condition](ttfab_by_condition.png)

![TTFAB vs model TTFT](ttft_sweep.png)

**Visual-verbal accuracy.** Every scripted question in every suite was answered correctly: 55 of 55 in the default suite. That includes a colour question asked 0.8 s after the circle changed colour, a position question 1 s after two objects swapped, "what changed?" after an object was removed, and the elliptical follow-up "and the square". The streaming ASR transcribed 73% of utterances word-perfect. The misses were British spellings ("colour") and clipped final syllables ("what change"), none of which changed an answer.

## Phase 4: interruption handling (barge-in)

Playback stopped a median 72 ms after the user started an interruption, and all 10 scripted interruptions finished under 150 ms (max 144 ms).

**Sequence on a speech onset while the agent is active:**

1. The audio thread's VAD confirms onset. While the agent speaks, one 32 ms window at p ≥ 0.5 is enough.
2. The server sends `interrupt` with the turn id *before* doing anything else. The client flushes its playout buffer (an AudioWorklet, so within one 2.7 ms render quantum) and discards any late packet of that turn.
3. The VLM stream, TTS worker and paced sender are cancelled synchronously (under 1 ms; unit-tested).
4. History keeps only the part of the answer the user actually heard, computed from the pacing clock and marked "\[interrupted by user\]".

| Interruption | Client: speech onset → playback stopped | Note |
| --- | --- | --- |
| "wait, where is the circle" (5 runs) | 17–43 ms | voiced onset, detected in one window |
| "stop, how many triangles" (5 runs) | 100–144 ms | Silero ignores the unvoiced "s" for 45–95 ms |
| Server only: detected onset → all tasks cancelled | 15 ms median |  |
| Stale assistant packets after `interrupt` | 0 | all suites |

On the local-VLM runs, where a fake model server shared the same two CPU cores, two "stop" interruptions took 159 and 162 ms. All of the extra time was Silero's onset delay on the "s", not detection or delivery.

**Not every new sound is an interruption.** The fast one-window rule now applies only while agent audio is actually playing. If the user starts talking again after end of turn but before any audio, they had not finished: the pending answer is dropped and their next words are merged into the same turn. If that sound turns out to be a blip, the original question is answered anyway. Before this change, a single VAD blip in that gap cancelled one answer in 55 turns.

**Echo trade-off.** With simulated residual echo at −30 dB (the agent's voice leaking back after the browser's echo cancellation), an earlier run of the one-window rule produced 1 false barge-in in 11 turns; the latest run produced none. A guarded setting (2 windows at p ≥ 0.7) produced none in 4 runs but slowed "stop" to about 160 ms. The fast setting is the default for headsets; the page's **On speakers** switch selects the guarded one.

With headphones, the browser client also ducks playback to 25% on a local loudness spike while the agent talks, restoring it after 400 ms if the server does not confirm. That softens the fricative case perceptually, but the figures above do not count it.

## Real vision model, prefix warming and the live demo

The recommended free model is Qwen3-VL running locally in Ollama, because it is the only option whose first-token time can be cut to just the question.

| Free option | Why or why not |
| --- | --- |
| **Qwen3-VL 2B or 4B in Ollama (default)** | No key, no network, no rate limits, private. The agent can prefill the image while the user talks. |
| Gemini Flash-Lite, free API key | Stronger answers, but an internet round trip on every turn; thinking cannot be fully disabled on 3.x models; free-tier data is used by Google. |
| Groq free tier | Its fast vision model, Llama 4 Scout, was shut down for free and developer tiers on July 17, 2026. |

**Prefix warming.** A VLM's first-token time is dominated by prefilling the system prompt, history and image tokens, none of which depend on the question. On speech onset, and on every new keyframe while the user talks, the session sends Ollama that context with an empty question and `num_predict: 1`. Ollama keeps the KV cache, so the real request at end of turn shares the prefix token for token and only the question remains. Identical options are kept between the two requests (a different context size would reload the model). When warming is on, the newest raw frame replaces the warmed keyframe only on a real scene change, so a few moving pixels do not throw the cache away.

Measured through the full pipeline with a fake Ollama that implements the real protocol and models a prefix cache (assumed 450 ms cold, 70 ms warm prefill): median TTFAB fell from 705 to 362 ms, and turns under 500 ms rose from 32% to 100%. These prefill timings are assumptions; `bench.vlm_probe` measures the real cold and warmed first-token time on the user's machine, and `run_local.sh` runs it before starting.

**Typed questions.** A text box sends the question over the same socket. It runs the same VLM and TTS path without VAD and interrupts the agent if it is speaking.

**Live demo.** `./run_local.sh` sets up a virtualenv, downloads the speech models, pulls the VLM, measures it, starts the server and opens the browser client; `cluster/agent.sbatch` does the same on a GPU server. The page shows the camera, live transcript, latency tiles and the image the model saw; the demo video is a screen recording of it.

The same browser test caught a bug the simulated client could not: assistant audio carries a 17-byte header, and the browser's 16-bit view of an odd offset threw on every packet, so the page had been silently dropping agent audio. Copying the payload before viewing it fixed playback.

## Reproducibility, limitations and next steps

Every number in this report regenerates from the repository with `make setup` followed by `make eval bench charts`, or inside Docker with `docker compose --profile bench run bench`.

| Command | What it produces |
| --- | --- |
| `./run_local.sh` | real-model live demo on a Mac or Linux laptop: local Qwen3-VL via Ollama (or `gemini`), latency probe, server, browser client |
| `make serve` | server and browser client on port 8765 (mock VLM unless `RTMM_LLM_BACKEND` is set) |
| `make test` | 17 unit tests (protocol, chunker, endpointer, vision gate, cancellation, gating, Ollama warming) and 1 end-to-end session; all 18 pass |
| `make eval` | `results/vad_eval.json`, `results/vision_eval.json` |
| `make bench` | `results/benchmark.json`: 10 suites, 18 sessions, per-turn stage traces |
| `python -m bench.vlm_probe` | cold vs warmed first-token time and decode speed of the configured real VLM |
| `make demo` | `demo/demo.mp4`, a recorded 74 s simulated session with its real audio |
| `python -m demo.browser_check` | the real browser client in headless Chrome with fake camera and mic, including the in-page recorder |

Models are downloaded from the sherpa-onnx GitHub releases (about 400 MB). `sherpa-onnx` is pinned to 1.12.40 because the 2.x wheels dropped the espeak-ng front end that Piper voices need.

**Limitations.**

- The cloud benchmarks simulate the VLM's timing. Real-model numbers come from `bench.vlm_probe` and `RTMM_LLM_BACKEND=ollama make bench-quick` on the user's machine. Hosted APIs cannot be prefix-warmed explicitly, so their network round trip adds to every turn.
- In-house costs on this 2-core VM are about 300 ms: Silero's end-of-speech tail (48 ms), one silent window plus speculative ASR finalisation (75 ms), waiting for the first clause (68 ms), CPU TTS (68 ms) and transport (16 ms). A shorter ASR tail clipped final syllables, and KittenTTS was 4–5× slower than Piper, so both stayed. Apple-silicon laptops run these stages faster.
- Barge-in on words that open with an unvoiced consonant ("stop", "so") is at the edge of the target, 100 to 162 ms. The client's local loudness duck softens playback within about 40 ms, but it is not counted in these figures.
- On open laptop speakers the agent's voice reaches the mic. The page's **On speakers** switch turns on the guarded barge-in setting (2 windows at p ≥ 0.7), which removed false barge-ins under simulated echo at a cost of about 160 ms on fricative onsets.
- The transport is a WebSocket over TCP, which is simple to debug. For lossy mobile networks the next step is WebRTC (Opus + jitter buffer); the session layer does not depend on the transport.
- One TTS worker per process is tuned for a single session. Many concurrent sessions need batched ASR/TTS services.


## Demo files

- `demo/demo.mp4`: a recorded 74 s simulated session with its real mic and agent audio, live transcript, per-turn TTFAB, both barge-ins, and the images the VLM received.
- `demo/browser_client_demo.mp4`: the browser client in headless Chrome (fake camera and mic), recorded with an in-page recorder that has since been removed: spoken, typed and interrupted turns, with both voices.
- The real-webcam demo: a screen recording of the browser client, with the agent running on the GPU server.
