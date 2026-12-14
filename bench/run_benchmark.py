"""End-to-end benchmark: spawns the server with each configuration, drives it with
the simulated real-time client, aggregates client-side metrics.

    python -m bench.run_benchmark                 # full suite (~16 min on 2 cores)
    python -m bench.run_benchmark --quick         # 1 run of the default config
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

from bench.sim_client import SimClient

ROOT = Path(__file__).resolve().parent.parent

SUITES = {
    # name: (env overrides, sim kwargs, runs)
    "default": ({}, {}, 5),
    "no_speculation": ({"RTMM_SPECULATIVE_MS": "100000"}, {}, 2),
    "ttft_100": ({"RTMM_MOCK_TTFT_MS": "100"}, {}, 1),
    "ttft_250": ({"RTMM_MOCK_TTFT_MS": "250"}, {}, 1),
    "ttft_350": ({"RTMM_MOCK_TTFT_MS": "350"}, {}, 1),
    "stress_net_jitter_30fps": ({}, {"net_delay": 40, "net_jitter": 30, "video_fps": 30}, 1),
    "residual_echo_-30dB": ({}, {"echo_db": -30}, 1),
    # local-VLM path through the protocol-faithful fake Ollama (cold 450 ms / warm 70 ms prefill,
    # assumed timings): measures what prefix warming buys end to end
    "ollama_sim_prewarm": ({"RTMM_LLM_BACKEND": "ollama", "RTMM_OLLAMA_URL": "http://127.0.0.1:11500",
                            "_FAKE_OLLAMA": "1"}, {}, 2),
    "ollama_sim_no_prewarm": ({"RTMM_LLM_BACKEND": "ollama", "RTMM_OLLAMA_URL": "http://127.0.0.1:11500",
                               "RTMM_PREWARM": "0", "_FAKE_OLLAMA": "1"}, {}, 2),
    # vLLM-style OpenAI-compatible server with prefix caching (cluster path), same fake timings
    "vllm_sim_prewarm": ({"RTMM_LLM_BACKEND": "openai", "RTMM_OPENAI_BASE_URL": "http://127.0.0.1:11500/v1",
                          "RTMM_OPENAI_MODEL": "fake", "RTMM_OPENAI_API_KEY": "none",
                          "RTMM_OPENAI_PREWARM": "1", "_FAKE_OLLAMA": "1"}, {}, 1),
    "residual_echo_-30dB_guarded": ({"RTMM_BARGEIN_ONSET_WINDOWS": "2", "RTMM_BARGEIN_THRESHOLD": "0.7"},
                                    {"echo_db": -30}, 2),
}


def pct(xs, q):
    xs = [x for x in xs if x is not None]
    return round(float(np.percentile(xs, q)), 1) if xs else None


def start_server(env_over: dict, port: int):
    env = {**os.environ, "PYTHONPATH": str(ROOT), "RTMM_PORT": str(port), "RTMM_LOG_LEVEL": "WARNING",
           **env_over}
    p = subprocess.Popen([sys.executable, "-m", "agent.server"], cwd=ROOT, env=env,
                         stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    for _ in range(120):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1)
            return p
        except Exception:
            time.sleep(0.25)
    p.kill()
    raise RuntimeError("server did not start: " + p.stderr.read().decode()[-2000:])


def summarise(runs: list[dict]) -> dict:
    turns = [t for r in runs for t in r["turns"]]
    ok = [t for t in turns if not t.get("missing")]
    cli = [t.get("ttfab_client_ms") for t in ok]
    srv = [t.get("ttfab_server_ms") for t in ok]
    lag = [t.get("vad_end_lag_ms") for t in ok]
    bi = [b for r in runs for b in r["bargeins"]]
    intended = [b for b in bi if b.get("client_ms") is not None]
    stages = {}
    for k in ("endpoint_wait", "llm_first_token_rel_eou", "first_chunk_ready_rel_eou",
              "first_tts_done_rel_eou", "first_audio_sent_rel_eou"):
        stages[k] = pct([(t.get("breakdown") or {}).get(k) for t in ok], 50)
    return {
        "runs": len(runs), "turns": len(turns), "turns_answered": len(ok),
        "ttfab_client_ms": {"p50": pct(cli, 50), "p90": pct(cli, 90), "p99": pct(cli, 99),
                            "mean": round(float(np.mean([c for c in cli if c is not None])), 1) if cli else None,
                            "under_500_pct": round(100 * np.mean([c < 500 for c in cli if c is not None]), 1)},
        "ttfab_server_ms": {"p50": pct(srv, 50), "p90": pct(srv, 90)},
        "vad_end_lag_ms_p50": pct(lag, 50),
        "stage_p50_ms": stages,
        "spec_hit_rate": round(float(np.mean([bool(t.get("spec_hit")) for t in ok])), 3) if ok else None,
        "visual_verbal_accuracy": round(float(np.mean([t["correct"] for t in turns])), 3),
        "asr_exact_rate": round(float(np.mean([(t.get("heard_as") or "") == t["said"] for t in ok])), 3),
        "image_tokens_mean": round(float(np.mean([t.get("image_tokens") or 0 for t in ok])), 1),
        "bargein": {"intended": len(intended), "all_events": len(bi),
                    "client_ms_p50": pct([b["client_ms"] for b in intended], 50),
                    "client_ms_max": max([b["client_ms"] for b in intended], default=None),
                    "client_ms_all": [b["client_ms"] for b in intended],
                    "server_cancel_ms_p50": pct([b["server_cancel_ms"] for b in bi], 50),
                    "vad_onset_error_ms_p50": pct([b.get("vad_onset_error_ms") for b in intended], 50)},
        "stale_packets": sum(r["stale_packets"] for r in runs),
        "vision": runs[-1].get("vision"),
    }


async def run_suite(name, env, sim_kw, n, port):
    fake = None
    if env.get("_FAKE_OLLAMA"):
        fake = subprocess.Popen([sys.executable, "-m", "bench.fake_ollama", "--port", "11500"], cwd=ROOT,
                                env={**os.environ, "PYTHONPATH": str(ROOT)},
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        time.sleep(2.5)
    p = start_server({k: v for k, v in env.items() if not k.startswith("_")}, port)
    runs = []
    try:
        for i in range(n):
            c = SimClient(f"ws://127.0.0.1:{port}/ws", seed=i, **sim_kw)
            r = await c.run()
            runs.append(r)
            s = summarise([r])
            print(f"  [{name} run {i}] ttfab p50={s['ttfab_client_ms']['p50']} acc={s['visual_verbal_accuracy']} "
                  f"barge={s['bargein']['client_ms_all']}", flush=True)
            await asyncio.sleep(1)
    finally:
        p.terminate()
        p.wait(10)
        if fake:
            fake.terminate()
            fake.wait(10)
    return runs


async def main(a):
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    results = json.loads(out.read_text()) if out.exists() and a.resume else {}
    suites = {"default": (*SUITES["default"][:2], 1)} if a.quick else SUITES
    if a.only:
        suites = {k: v for k, v in suites.items() if k in a.only.split(",")}
    for name, (env, kw, n) in suites.items():
        if name in results and a.resume:
            continue
        print(f"== {name} ({n} run{'s' if n > 1 else ''})", flush=True)
        runs = await run_suite(name, env, kw, n, a.port)
        results[name] = {"summary": summarise(runs), "runs": runs, "env": env, "sim": kw}
        out.write_text(json.dumps(results, indent=1))
        print(json.dumps(results[name]["summary"], indent=1), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/benchmark.json")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--only", default="")
    ap.add_argument("--port", type=int, default=8790)
    asyncio.run(main(ap.parse_args()))
