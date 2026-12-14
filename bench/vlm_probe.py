"""Measure your real VLM's latency the way the agent uses it.

For each model it reports, over several rounds:
  cold TTFT   new image + question in one request (what you pay without warming)
  warm TTFT   image prefilled while "the user talks", then only the question
  decode      tokens/s after the first token
and an estimated TTFAB = warm TTFT + this machine's in-house pipeline overhead.

    python -m bench.vlm_probe                                    # Ollama, qwen3-vl:2b-instruct
    python -m bench.vlm_probe --models qwen3-vl:2b-instruct,qwen3-vl:4b-instruct,gemma3:4b
    python -m bench.vlm_probe --backend gemini                   # needs RTMM_GEMINI_API_KEY
    python -m bench.vlm_probe --image photo.jpg
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import statistics
import time
from types import SimpleNamespace

import cv2

from agent.config import Config
from agent.llm.base import TurnInput

QUESTIONS = ["what do you see", "what color is the biggest object", "how many objects are there",
             "describe it in one sentence"]


def keyframe(img, side=None, patch=None):
    c = Config.from_env()                 # same image size/grid as the agent (RTMM_VLM_PATCH etc.)
    side, patch = side or c.vlm_image_side, patch or c.vlm_patch
    s = min(1.0, side / max(img.shape[:2]))
    w = max(patch, int(img.shape[1] * s) // patch * patch)
    h = max(patch, int(img.shape[0] * s) // patch * patch)
    jpg = cv2.imencode(".jpg", cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA),
                       [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
    return SimpleNamespace(b64=base64.b64encode(jpg).decode())


def images(path: str | None, n: int):
    if path:
        img = cv2.imread(path)
        # slightly different crops = different images, like successive keyframes
        return [keyframe(img[i * 4:, i * 4:]) for i in range(n)]
    from bench import scene as S
    r = S.Renderer(0)
    return [keyframe(r.render(t)) for t in (2.0, 9.0, 16.0, 30.0, 50.0, 60.0)[:n]]


async def ttft_and_rate(vlm, turn):
    t0 = time.perf_counter()
    first, n, text = None, 0, ""
    async for tok in vlm.stream(turn):
        if first is None:
            first = time.perf_counter()
        n += 1
        text += tok
    end = time.perf_counter()
    rate = (n - 1) / (end - first) if n > 1 and end > first else float("nan")
    return (first - t0) * 1000 if first else float("nan"), rate, text.strip()


async def probe(cfg: Config, rounds: int, image: str | None):
    from agent.models import Models
    cfg.tts_backend = "mock"
    m = Models(cfg)
    vlm = m.vlm
    print(f"\n== {vlm.name}")
    t0 = time.perf_counter()
    await vlm.warmup()
    print(f"   load/connect: {(time.perf_counter() - t0) * 1000:.0f} ms")
    imgs = images(image, rounds * 2)
    cold, warm, rates = [], [], []
    for i in range(rounds):
        c, r, txt = await ttft_and_rate(vlm, TurnInput(QUESTIONS[i % 4], [imgs[2 * i]]))
        cold.append(c)
        rates.append(r)
        if getattr(vlm, "supports_prewarm", False):
            vlm.prewarm(TurnInput("", [imgs[2 * i + 1]]))
            await vlm.wait_warm(timeout=30)
            w, r2, txt = await ttft_and_rate(vlm, TurnInput(QUESTIONS[(i + 1) % 4], [imgs[2 * i + 1]]))
            warm.append(w)
            rates.append(r2)
        print(f"   round {i + 1}: cold {c:6.0f} ms" + (f" | warm {warm[-1]:6.0f} ms" if warm else "")
              + f" | {txt[:70]!r}")
    med = statistics.median
    good = [r for r in rates if r == r]              # drop NaN (one-chunk answers)
    res = {"model": vlm.name, "cold_ttft_ms": round(med(cold)),
           "decode_tok_s": round(med(good), 1) if good else None}
    if warm:
        res["warm_ttft_ms"] = round(med(warm))
    best = res.get("warm_ttft_ms", res["cold_ttft_ms"])
    # in-house overhead on a 2-core cloud VM was ~300 ms (VAD tail, speculative ASR,
    # first clause, CPU TTS, transport); Apple-silicon laptops are typically faster
    print(f"   median: cold {res['cold_ttft_ms']} ms" + (f", warm {res['warm_ttft_ms']} ms" if warm else "")
          + f", decode {res['decode_tok_s']} tok/s")
    print(f"   expected TTFAB ~ {best + 250:.0f}-{best + 300:.0f} ms (VLM {best} ms + pipeline 250-300 ms)")
    await vlm.close()
    return res


async def amain(a):
    out = []
    for model in a.models.split(","):
        cfg = Config.from_env(llm_backend=a.backend)
        if a.backend == "ollama":
            cfg.ollama_model = model.strip()
        elif a.backend == "gemini" and model.strip() != "default":
            cfg.gemini_model = model.strip()
        try:
            out.append(await probe(cfg, a.rounds, a.image))
        except Exception as e:
            print(f"   {model}: failed - {e!r}")
    if len(out) > 1:
        best = min(out, key=lambda r: r.get("warm_ttft_ms", r["cold_ttft_ms"]))
        print(f"\nFastest: {best['model']}  ->  RTMM_LLM_BACKEND={a.backend} "
              + (f"RTMM_OLLAMA_MODEL={best['model'].split(':', 1)[1]}" if a.backend == "ollama" else ""))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="ollama", choices=["ollama", "gemini", "openai"])
    ap.add_argument("--models", default="qwen3-vl:2b-instruct")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--image", default=None)
    asyncio.run(amain(ap.parse_args()))
