"""Phase 2 evaluation: compute saved vs. visual information retained.

Replays the synthetic webcam (noise + flicker + hand-held jitter) through the
VisualBuffer and compares it with naive baselines.

Metrics
  event_recall      fraction of scripted semantic changes captured by a keyframe
                    within `--window` ms (information retention)
  capture_latency   ms from the change to the capturing keyframe
  false_keyframes   keyframes not explained by a change or heartbeat
  frames_full_proc  frames that needed a full decode + resize + analysis
  tokens/turn       image tokens sent to the VLM per turn vs. baselines
  state_accuracy    for each probe time, does the freshest keyframe (after
                    refresh_for_query) describe the true scene?
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from agent.config import Config
from agent.vision.buffer import VisualBuffer, image_tokens
from bench import scene as S


def truth_summary(t):
    return sorted((o.color, o.shape) for o in S.state_at(t))


def run(cfg: Config, seed=0, fps=S.FPS, duration=S.DURATION, window=400, jitter=True, noise=5.0):
    r = S.Renderer(seed, noise=noise, jitter=jitter)
    vb = VisualBuffer(cfg)
    keys, probes = [], []
    probe_ts = [t.at + 1.5 for t in S.TURNS]  # roughly when each question is answered
    n = int(duration * fps)
    enc_ms = 0.0
    for i in range(n):
        t = i / fps
        j0 = time.perf_counter()
        jpg = S.jpeg(r.render(t))
        enc_ms += (time.perf_counter() - j0) * 1000
        kf = vb.ingest(jpg, t * 1000)
        if kf:
            keys.append((t, kf.reason, kf.score, kf.facts["summary"]))
        while probe_ts and t >= probe_ts[0]:
            pt = probe_ts.pop(0)
            vb.refresh_for_query()
            sel = vb.select_for_turn()
            latest = sel["images"][-1]
            got = sorted((o["color"], o["shape"]) for o in latest.facts["objects"])
            probes.append({"t": pt, "ok": got == truth_summary(t), "tokens": sel["tokens"],
                           "n_images": len(sel["images"])})
    changes = S.change_times()
    caught, lat = 0, []
    for c in changes:
        hits = [k for k in keys if c <= k[0] <= c + window / 1000]
        if hits:
            caught += 1
            lat.append((hits[0][0] - c) * 1000)
    explained = sum(1 for k in keys if k[1] in ("first", "heartbeat")
                    or any(c <= k[0] <= c + 1.0 for c in changes))
    st = vb.stats.to_dict()
    w, h = st["src_size"]
    full_tokens = image_tokens(w, h, cfg.vlm_patch)
    return {
        "frames": n, "keyframes": len(keys),
        "frames_full_processed_pct": round(100 * len(keys) / n, 2),
        "event_recall": round(caught / len(changes), 3),
        "capture_latency_ms_mean": round(float(np.mean(lat)), 1) if lat else None,
        "false_keyframes": len(keys) - explained,
        "gate_ms_avg": st["gate_ms_avg"], "keyframe_ms_avg": st["keyframe_ms_avg"],
        "probe_state_accuracy": round(np.mean([p["ok"] for p in probes]), 3),
        "tokens_per_turn_mean": round(float(np.mean([p["tokens"] for p in probes])), 1),
        "baseline_tokens": {
            "every_frame_10s_window": int(fps * 10 * full_tokens),
            "1fps_10s_window": int(10 * full_tokens),
            "single_frame_full_res": int(full_tokens),
        },
        "keyframe_log": [(round(k[0], 2), k[1], round(k[2], 3)) for k in keys],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/vision_eval.json")
    a = ap.parse_args()
    base = Config()
    rows = {}
    for name, kw, rk in [
        ("tuned (default)", {}, {}),
        ("clean camera", {}, {"jitter": False, "noise": 1.0}),
        ("dHash-only gate (d>=6)", {"change_threshold": 2.0, "hash_distance": 6}, {}),
        ("no change gate (4 s heartbeat only)", {"change_threshold": 2.0, "hash_distance": 65}, {}),
        ("uniform 1 fps sampling", {"change_threshold": -1.0, "hash_distance": 65,
                                    "min_keyframe_gap_ms": 1000}, {}),
    ]:
        cfg = Config(**{**base.__dict__, **kw})
        rows[name] = run(cfg, **rk)
        r = rows[name]
        print(f"{name:34s} keyframes={r['keyframes']:4d} ({r['frames_full_processed_pct']}%) "
              f"recall={r['event_recall']} lat={r['capture_latency_ms_mean']} false={r['false_keyframes']} "
              f"probe_acc={r['probe_state_accuracy']} tok/turn={r['tokens_per_turn_mean']}")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(rows, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
