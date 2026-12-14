"""Phase 1 evaluation: VAD precision/recall + endpointing quality.

Corpus: synthetic utterances (Piper voice) separated by 0.6-1.6 s gaps, mixed with
white noise, low-frequency fan hum, or keyboard-like clicks at several SNRs. Frame
labels come from the clean signal envelope. Some utterances contain a deliberate
mid-sentence pause (350 ms) after a continuation word ("what color is the ... circle")
to test that the adaptive endpointer does not cut the user off.

Reports, per VAD backend x noise x SNR:
  precision / recall / F1 at 32 ms window level
  onset latency (true start -> onset event)
  EOU delay (true end -> end-of-utterance event)
  premature cuts (EOU fired inside a mid-sentence pause)
  spurious utterances (EOU events with no true utterance)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from agent.audio.vad import WINDOW, EnergyVAD, Endpointer, SileroVAD
from agent.config import Config
from agent.models import VAD_PATH
from bench.sim_client import speech_clip

SR = 16000
SENTS = ["what color is the circle", "how many objects do you see", "and the square",
         "where is the blue square", "describe what you see in front of you", "what changed",
         "tell me everything you can see", "wait where is the circle", "stop",
         "what shape is the yellow object", "can you read the label on the box",
         "is the light on"]
PAUSED = [("what color is the", "circle on the left"), ("how many of the", "red ones are there"),
          ("tell me about the", "thing in my hand")]


def build(seed=0):
    rng = np.random.default_rng(seed)
    parts, labels, utts = [], [], []
    t = 0

    def add(x, lab):
        nonlocal t
        parts.append(x)
        labels.append(np.full(len(x), lab, np.uint8))
        t += len(x)

    add(np.zeros(int(1.0 * SR), np.float32), 0)
    items = [("s", s) for s in SENTS] + [("p", p) for p in PAUSED]
    rng.shuffle(items)
    for kind, it in items:
        start = t
        pauses = []
        if kind == "s":
            add(speech_clip(it), 1)
            text = it
        else:
            add(speech_clip(it[0]), 1)
            ps = t
            add(np.zeros(int(0.35 * SR), np.float32), 2)  # 2 = intra-utterance pause
            pauses.append((ps, t))
            add(speech_clip(it[1]), 1)
            text = " ".join(it)
        utts.append({"start": start, "end": t, "pauses": pauses, "text": text})
        add(np.zeros(int(rng.uniform(0.6, 1.6) * SR), np.float32), 0)
    return np.concatenate(parts), np.concatenate(labels), utts


def noise(kind, n, rng):
    if kind == "white":
        return rng.normal(0, 1, n)
    if kind == "hum":   # fan / HVAC: 50-150 Hz tones + brown noise
        tt = np.arange(n) / SR
        b = np.cumsum(rng.normal(0, 1, n))
        b -= np.convolve(b, np.ones(400) / 400, "same")
        return np.sin(2 * np.pi * 60 * tt) + 0.5 * np.sin(2 * np.pi * 120 * tt) + 0.05 * b
    if kind == "clicks":  # keyboard: sparse decaying impulses
        x = rng.normal(0, 0.05, n)
        for p in rng.integers(0, n - 400, n // 2400):
            x[p:p + 400] += rng.normal(0, 1, 400) * np.exp(-np.arange(400) / 60) * 6
        return x
    raise ValueError(kind)


def evaluate(vad_name, clean, lab, utts, kind, snr, cfg: Config, transcripts: dict):
    rng = np.random.default_rng(1)
    speech_rms = np.sqrt(np.mean(clean[lab == 1] ** 2))
    nz = noise(kind, len(clean), rng)
    nz *= speech_rms / (np.sqrt(np.mean(nz ** 2)) * 10 ** (snr / 20))
    x = (clean + nz).astype(np.float32)
    vad = SileroVAD(VAD_PATH) if vad_name == "silero" else EnergyVAD()
    ep = Endpointer(cfg.vad_threshold, cfg.vad_neg_threshold, cfg.vad_onset_windows,
                    cfg.min_utterance_ms, cfg.endpoint_fast_ms, cfg.endpoint_slow_ms, cfg.speculative_ms)
    nW = len(x) // WINDOW
    pred = np.zeros(nW, bool)
    truth = np.zeros(nW, bool)
    onsets, eous = [], []
    cur_text = ""
    for i in range(nW):
        w = x[i * WINDOW:(i + 1) * WINDOW]
        p = vad(w)
        pred[i] = p >= cfg.vad_threshold
        truth[i] = (lab[i * WINDOW:(i + 1) * WINDOW] == 1).mean() >= 0.5
        t_ms = i * WINDOW / SR * 1000
        # transcript stand-in: the words of the utterance spoken so far (the ASR is
        # evaluated separately); lets the adaptive endpointer behave as in production
        s = i * WINDOW
        u = next((u for u in utts if u["start"] <= s < u["end"] + SR), None)
        if u:
            cur_text = transcripts.get((u["text"], s >= max([pe for _, pe in u["pauses"]], default=0) + int(0.3 * SR)), u["text"])
        for e in ep.step(p, t_ms, cur_text):
            if e.kind == "onset":
                onsets.append(e.t_ms)
            elif e.kind == "eou":
                eous.append((e.t_ms, i * WINDOW / SR * 1000))
    tp = (pred & truth).sum()
    prec = tp / max(pred.sum(), 1)
    rec = tp / max(truth.sum(), 1)
    onset_lat, eou_delay, cuts, matched = [], [], 0, set()
    for u in utts:
        us, ue = u["start"] / SR * 1000, u["end"] / SR * 1000
        o = [t for t in onsets if us - 100 <= t <= us + 400]
        if o:
            onset_lat.append(o[0] - us)
        for _, fired in eous:
            for ps, pe in u["pauses"]:
                if ps / SR * 1000 <= fired <= pe / SR * 1000 + 50:
                    cuts += 1
        e = [f for _, f in eous if ue <= f <= ue + 1500]
        if e:
            eou_delay.append(e[0] - ue)
            matched.add(e[0])
    spurious = sum(1 for _, f in eous if f not in matched and not any(
        u["start"] / SR * 1000 <= f <= u["end"] / SR * 1000 for u in utts))
    return {"vad": vad_name, "noise": kind, "snr_db": snr, "precision": round(float(prec), 3),
            "recall": round(float(rec), 3), "f1": round(float(2 * prec * rec / max(prec + rec, 1e-9)), 3),
            "onset_latency_ms": round(float(np.mean(onset_lat)), 1) if onset_lat else None,
            "eou_delay_ms_p50": round(float(np.median(eou_delay)), 1) if eou_delay else None,
            "eou_detected": f"{len(eou_delay)}/{len(utts)}", "premature_cuts": cuts,
            "paused_utterances": sum(1 for u in utts if u["pauses"]), "spurious_eou": spurious}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/vad_eval.json")
    a = ap.parse_args()
    cfg = Config.from_env()
    clean, lab, utts = build()
    # before the pause the running transcript is the first half (ends in a continuation word)
    transcripts = {}
    for f, s in PAUSED:
        transcripts[(f + " " + s, False)] = f
        transcripts[(f + " " + s, True)] = f + " " + s
    rows = []
    for vad in ("silero", "energy"):
        for kind in ("white", "hum", "clicks"):
            for snr in (30, 20, 10, 5):
                r = evaluate(vad, clean, lab, utts, kind, snr, cfg, transcripts)
                rows.append(r)
                print(json.dumps(r))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(rows, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
