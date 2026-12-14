"""Static charts for the report: reads results/*.json, writes figures/*.png (replacing the old ones)."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent   # project folder, wherever this is run from
R = ROOT / "results"     # benchmark / evaluation data
D = ROOT / "figures"     # charts, linked from README.md and embedded in REPORT.pdf
D.mkdir(exist_ok=True)
BLUE, ORANGE, AQUA, YELLOW, VIOLET = "#257de0", "#f47230", "#00b894", "#f2a600", "#6a4ce2"
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "axes.spines.left": False, "figure.dpi": 160, "axes.titleweight": "bold",
    "axes.titlesize": 11, "axes.titlelocation": "left", "axes.titlecolor": INK,
})


def ttfab_by_condition(b):
    labels = {"default": "Default (5 runs)", "no_speculation": "No speculative pipeline",
              "ttft_100": "VLM TTFT 100 ms", "ttft_250": "VLM TTFT 250 ms", "ttft_350": "VLM TTFT 350 ms",
              "stress_net_jitter_30fps": "40±30 ms net jitter + 30 fps video",
              "residual_echo_-30dB": "Residual echo −30 dB",
              "ollama_sim_prewarm": "Local VLM + prefix warming*",
              "ollama_sim_no_prewarm": "Local VLM, no warming*"}
    keys = [k for k in labels if k in b]
    fig, ax = plt.subplots(figsize=(8, 0.55 * len(keys) + 1.2))
    rng = np.random.default_rng(0)
    for i, k in enumerate(keys):
        v = [t["ttfab_client_ms"] for r in b[k]["runs"] for t in r["turns"] if t.get("ttfab_client_ms")]
        y = len(keys) - 1 - i
        ax.scatter(v, y + rng.uniform(-0.18, 0.18, len(v)), s=14, color=BLUE, alpha=0.55, lw=0)
        p50 = np.median(v)
        ax.plot([p50, p50], [y - 0.3, y + 0.3], color=INK, lw=2, solid_capstyle="round")
        ax.text(max(v) + 15, y, f"p50 {p50:.0f}", va="center", fontsize=9, color=INK)
    ax.axvline(500, color=INK2, lw=1, ls="--")
    ax.text(503, len(keys) - 0.45, "500 ms target", color=INK2, fontsize=8)
    ax.set_yticks(range(len(keys)), [labels[k] for k in reversed(keys)])
    ax.set_xlabel("Client-measured TTFAB (ms): last voiced sample → first audio byte")
    ax.grid(axis="y", visible=False)
    ax.set_title("Time to first audio byte, per turn")
    if "ollama_sim_prewarm" in b:
        fig.text(0.01, 0.005, "* fake Ollama with assumed prefill timings: 450 ms cold, 70 ms warm",
                 fontsize=7.5, color=INK2)
    fig.tight_layout()
    fig.savefig(D / "ttfab_by_condition.png")


def waterfall(b):
    ok = [t for r in b["default"]["runs"] for t in r["turns"] if t.get("breakdown") and t.get("spec_hit")]
    med = lambda f: float(np.median([f(t) for t in ok]))
    lag = med(lambda t: t["vad_end_lag_ms"])
    ep = med(lambda t: t["breakdown"]["endpoint_wait"])
    start = med(lambda t: t["breakdown"]["endpoint_wait"] - t["breakdown"]["spec_lead"])
    tok = med(lambda t: t["breakdown"]["endpoint_wait"] + t["breakdown"]["llm_first_token_rel_eou"])
    chunk = med(lambda t: t["breakdown"]["endpoint_wait"] + t["breakdown"]["first_chunk_ready_rel_eou"])
    tts = med(lambda t: t["breakdown"]["endpoint_wait"] + t["breakdown"]["first_tts_done_rel_eou"])
    cli = med(lambda t: t["ttfab_client_ms"])
    rows = [("Silero tail (VAD still 'speech')", 0, lag, INK2),
            ("Silence → speculative ASR finalise", lag, lag + start, AQUA),
            ("VLM time-to-first-token (simulated)", lag + start, lag + tok, VIOLET),
            ("Tokens until first clause", lag + tok, lag + chunk, YELLOW),
            ("TTS of first clause", lag + chunk, lag + tts, ORANGE),
            ("Send + network + client", lag + tts, cli, BLUE)]
    fig, ax = plt.subplots(figsize=(8, 3.2))
    for i, (n, a, z, c) in enumerate(rows):
        y = len(rows) - 1 - i
        ax.barh(y, z - a, left=a, height=0.55, color=c)
        ax.text(z + 6, y, f"{n}  {z - a:.0f} ms", va="center", fontsize=8.5, color=INK)
    eou = lag + ep
    ax.axvline(eou, color=INK, lw=1, ls=":")
    ax.text(eou + 3, -0.85, f"end-of-utterance confirmed ({eou:.0f} ms)", fontsize=8, color=INK)
    ax.axvline(500, color=INK2, lw=1, ls="--")
    ax.set_yticks([])
    ax.set_xlim(0, 900)
    ax.set_ylim(-1.1, len(rows) - 0.4)
    ax.set_xlabel("ms after the user's last voiced sample (median of default runs)")
    ax.set_title(f"Where the {cli:.0f} ms go: the VLM and TTS start before the turn is confirmed")
    fig.tight_layout()
    fig.savefig(D / "latency_waterfall.png")


def ttft_sweep(b):
    pts = []
    for k, t in (("ttft_100", 100), ("default", 180), ("ttft_250", 250), ("ttft_350", 350)):
        if k in b:
            s = b[k]["summary"]["ttfab_client_ms"]
            pts.append((t, s["p50"], s["p90"]))
    if not pts:
        return
    x, p50, p90 = zip(*pts)
    fig, ax = plt.subplots(figsize=(6, 3.4))
    ax.plot(x, p50, color=BLUE, lw=2, marker="o", ms=8, mec="white", mew=2)
    ax.plot(x, p90, color=ORANGE, lw=2, marker="o", ms=8, mec="white", mew=2)
    ax.text(x[-1] + 8, p50[-1], "p50", color=INK, va="center")
    ax.text(x[-1] + 8, p90[-1], "p90", color=INK, va="center")
    ax.axhline(500, color=INK2, lw=1, ls="--")
    ax.text(x[0], 507, "500 ms target", color=INK2, fontsize=8)
    ax.set_xlabel("Simulated VLM time-to-first-token (ms)")
    ax.set_ylabel("Client TTFAB (ms)")
    ax.set_xlim(80, 390)
    ax.set_title("TTFAB vs. model TTFT")
    fig.tight_layout()
    fig.savefig(D / "ttft_sweep.png")


def vad_f1():
    rows = json.load(open(R / "vad_eval.json"))
    fig, axs = plt.subplots(1, 3, figsize=(9, 2.9), sharey=True)
    for ax, kind in zip(axs, ("white", "hum", "clicks")):
        for vad, c in (("silero", BLUE), ("energy", ORANGE)):
            r = sorted([x for x in rows if x["vad"] == vad and x["noise"] == kind], key=lambda x: -x["snr_db"])
            snr = [x["snr_db"] for x in r]
            f1 = [x["f1"] for x in r]
            ax.plot(snr, f1, color=c, lw=2, marker="o", ms=7, mec="white", mew=1.5)
            ax.text(snr[-1] - 0.6, f1[-1], "Silero" if vad == "silero" else "Energy", color=INK,
                    fontsize=8, va="center", ha="right")
        ax.invert_xaxis()
        ax.set_title({"white": "White noise", "hum": "Fan hum", "clicks": "Keyboard clicks"}[kind])
        ax.set_xlabel("SNR (dB)")
        ax.set_xticks([30, 20, 10, 5])
    axs[0].set_ylabel("Frame-level F1")
    axs[0].set_ylim(0.35, 1.0)
    fig.tight_layout()
    fig.savefig(D / "vad_f1.png")


def main():
    b = json.load(open(R / "benchmark.json"))
    ttfab_by_condition(b)
    waterfall(b)
    ttft_sweep(b)
    vad_f1()
    print("charts written to", D)


if __name__ == "__main__":
    main()
