"""Records one simulated real-time session against the live server and renders it
as demo/demo.mp4 (1280x720, 15 fps, with the actual mic + agent audio).

Everything shown is from the recorded run: the camera frames streamed, the audio
the simulated user spoke, the audio the client actually played (including the
flush on barge-in), the server events and the client-side latency measurements.

    python -m demo.make_demo [--reuse]      (--reuse: re-render the last recording)
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import json
import pickle
import subprocess
import sys
import textwrap
from pathlib import Path

import cv2
import numpy as np
import soundfile as sf
from PIL import Image, ImageDraw, ImageFont

from bench import scene as S
from bench.run_benchmark import start_server
from bench.sim_client import SimClient

OUT = Path(__file__).resolve().parent
W, H, FPS, SR = 1280, 720, 15, 16000
BG, PANEL, LINE = (15, 17, 21), (24, 27, 34), (40, 45, 56)
TXT, MUTED = (230, 232, 238), (140, 146, 163)
BLUE, ORANGE, GREEN, YELLOW, RED, VIOLET = (91, 157, 255), (244, 114, 48), (62, 207, 142), (255, 184, 77), (255, 107, 107), (180, 140, 255)
FONT = "/usr/share/fonts/opentype/inter/Inter-Regular.otf"
FONT_B = "/usr/share/fonts/opentype/inter/Inter-SemiBold.otf"


def font(sz, bold=False):
    try:
        return ImageFont.truetype(FONT_B if bold else FONT, sz)
    except OSError:
        return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", sz)


F = {k: font(*v) for k, v in {"t": (22, True), "h": (15, True), "b": (15,), "s": (12,), "big": (30, True),
                              "m": (13,)}.items()}


# ---------------------------------------------------------------- record
async def record(port):
    c = SimClient(f"ws://127.0.0.1:{port}/ws", seed=0, record="1")
    res = await c.run()
    return {"res": res, "events": c.events, "t0": c.t0_wall, "first_audio": c.first_audio,
            "mic": np.concatenate(c.rec_in), "play": np.concatenate(c.rec_play),
            "speech": [m for _, _, m in c.speech]}


# ---------------------------------------------------------------- timeline model
def build_timeline(d):
    t0 = d["t0"]
    T = lambda ms: (ms - t0) / 1000
    res = d["res"]
    ttfab = {t["turn_id"]: t["ttfab_client_ms"] for t in res["turns"] if t.get("turn_id")}
    barge = {b["turn_id"]: b["client_ms"] for b in res["bargeins"]}
    tl = []  # (t, kind, payload)
    for ev in d["events"]:
        t = T(ev["_rx"])
        k = ev["type"]
        if k == "transcript_final" and ev.get("text"):
            tl.append((t, "user", ev["text"]))
        elif k == "assistant_chunk":
            tl.append((t, "agent", (ev["turn_id"], ev["text"])))
        elif k == "interrupt":
            tl.append((t, "interrupt", ev["turn_id"]))
        elif k == "barge_in":
            tl.append((t, "barge", (ev["turn_id"], barge.get(ev["turn_id"]), ev["cancel_ms"])))
        elif k == "turn_start" and ev.get("images"):
            tl.append((t, "images", (ev["turn_id"], ev["images"], ev["speculative"], ev["image_tokens"])))
        elif k == "keyframe":
            tl.append((t, "kf", ev))
        elif k == "speech_start":
            tl.append((t, "speech", None))
        elif k == "transcript_partial":
            tl.append((t, "partial", ev["text"]))
    for tid, ms in d["first_audio"].items():
        tl.append((T(ms), "first_audio", (int(tid), ttfab.get(int(tid)))))
    tl.sort(key=lambda x: x[0])
    return tl


# ---------------------------------------------------------------- render
def render(d, path: Path):
    tl = build_timeline(d)
    mic, play = d["mic"], d["play"]
    dur = len(mic) / SR
    rnd = S.Renderer(0)
    title_s = 3.5
    mix = np.clip(mic + 0.9 * play[:len(mic)], -1, 1)
    mix = np.concatenate([np.zeros(int(title_s * SR), np.float32), mix])   # silence under the title card
    sf.write(OUT / "_mix.wav", mix, SR)
    proc = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
         "-r", str(FPS), "-i", "-", "-i", str(OUT / "_mix.wav"), "-c:v", "libx264", "-preset", "veryfast",
         "-crf", "23", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k", "-shortest", str(path)],
        stdin=subprocess.PIPE)

    st = {"log": [], "agent_turn": None, "images": None, "ttfabs": [], "last_ttfab": None, "barge": None,
          "kf": None, "interrupted_until": -1, "partial": "", "listening": False, "kfs": []}
    i = 0
    n_frames = int(dur * FPS)
    title_frames = int(title_s * FPS)
    for f in range(title_frames):
        proc.stdin.write(title_card().tobytes())
    for fi in range(n_frames):
        t = fi / FPS
        while i < len(tl) and tl[i][0] <= t:
            apply(st, tl[i])
            i += 1
        img = frame(st, t, rnd, mic, play)
        proc.stdin.write(img.tobytes())
    proc.stdin.close()
    proc.wait()
    (OUT / "_mix.wav").unlink()


def title_card():
    im = Image.new("RGB", (W, H), BG)
    dr = ImageDraw.Draw(im)
    dr.text((80, 170), "Real-time multimodal voice agent", font=font(40, True), fill=TXT)
    dr.text((80, 230), "Simulated live session: continuous webcam + microphone over WebSocket", font=font(22), fill=MUTED)
    lines = [
        ("Real, on CPU:", "Silero VAD · streaming Zipformer ASR · Piper TTS · OpenCV keyframe gate · asyncio pipeline"),
        ("Simulated:", "the user (synthetic voice + synthetic camera scene) and the VLM's timing"),
        ("", "(grounded mock VLM: answers computed from the frames actually selected, 180 ms TTFT)"),
        ("Watch for:", "TTFAB per turn · speculative pipelining · two barge-ins · scene changes"),
    ]
    y = 320
    for a, b in lines:
        dr.text((80, y), a, font=font(18, True), fill=BLUE)
        dr.text((230, y), b, font=font(18), fill=TXT)
        y += 38
    return np.asarray(im)


def apply(st, ev):
    t, k, p = ev
    if k == "user":
        st["log"].append(("you", p, None))
        st["listening"] = False
        st["partial"] = ""
    elif k == "partial":
        st["partial"] = p
    elif k == "speech":
        st["listening"] = True
    elif k == "agent":
        tid, txt = p
        if st["agent_turn"] != tid or not st["log"] or st["log"][-1][0] != "agent":
            st["log"].append(("agent", txt, None))
            st["agent_turn"] = tid
        else:
            st["log"][-1] = ("agent", st["log"][-1][1] + " " + txt, None)
    elif k == "interrupt":
        if st["log"] and st["log"][-1][0] == "agent":
            st["log"][-1] = ("agent", st["log"][-1][1], "interrupted")
        st["interrupted_until"] = t + 1.2
    elif k == "barge":
        st["barge"] = p
        st["log"].append(("sys", f"barge-in: playback stopped {p[1]:.0f} ms after the user started talking "
                                 f"(server cancel {p[2]:.0f} ms)" if p[1] else "barge-in", None))
    elif k == "images":
        st["images"] = p
    elif k == "first_audio":
        tid, ms = p
        if ms:
            st["last_ttfab"] = ms
            st["ttfabs"].append(ms)
    elif k == "kf":
        st["kf"] = p
        st["kfs"].append((t, p["reason"]))


def frame(st, t, rnd, mic, play):
    im = Image.new("RGB", (W, H), BG)
    dr = ImageDraw.Draw(im)
    dr.text((20, 14), "Real-time multimodal voice agent", font=F["t"], fill=TXT)
    dr.text((W - 220, 18), f"t = {t:5.1f} s", font=F["h"], fill=MUTED)
    # camera
    cam = cv2.cvtColor(rnd.render(t), cv2.COLOR_BGR2RGB)
    im.paste(Image.fromarray(cam).resize((560, 420)), (20, 56))
    sample = int(t * SR)
    agent_on = np.abs(play[max(0, sample - 800):sample]).max(initial=0) > 0.01
    user_on = st["listening"]
    if t < st["interrupted_until"]:
        badge(dr, 30, 440, "INTERRUPTED · playback flushed", RED)
    elif agent_on:
        badge(dr, 30, 440, "AGENT SPEAKING", GREEN)
    elif user_on:
        badge(dr, 30, 440, "LISTENING", BLUE)
    dr.text((30, 64), "webcam stream · 15 fps · 640x480 JPEG", font=F["s"], fill=(250, 250, 250))
    # model sees
    dr.text((20, 488), "What the VLM received this turn", font=F["h"], fill=TXT)
    if st["images"]:
        tid, ims, spec, tok = st["images"]
        x = 20
        for imd in ims[-2:]:
            raw = cv2.imdecode(np.frombuffer(base64.b64decode(imd["b64"]), np.uint8), cv2.IMREAD_COLOR)
            th = Image.fromarray(cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)).resize((176, 132))
            im.paste(th, (x, 512))
            dr.text((x, 648), f"{imd['reason']}: {imd['summary'][:30]}", font=F["s"], fill=MUTED)
            x += 190
        dr.text((400, 520), f"turn {tid}", font=F["m"], fill=MUTED)
        dr.text((400, 540), f"{len(ims)} image{'s' if len(ims) > 1 else ''} · ~{tok} tokens", font=F["m"], fill=TXT)
        dr.text((400, 560), "started speculatively" if spec else "started at end of turn", font=F["m"],
                fill=VIOLET if spec else MUTED)
    if st["kf"]:
        s = st["kf"]["stats"]
        dr.text((400, 600), f"frames in: {s['frames_in']}", font=F["m"], fill=MUTED)
        dr.text((400, 618), f"keyframes: {s['keyframes']} ({100 * s['keyframe_rate']:.1f}%)", font=F["m"], fill=MUTED)
        dr.text((400, 636), f"gate cost: {s['gate_ms_avg']:.1f} ms/frame", font=F["m"], fill=MUTED)
    # metric tiles
    p50 = float(np.median(st["ttfabs"])) if st["ttfabs"] else None
    tiles = [("Last TTFAB", st["last_ttfab"], 500), ("Median TTFAB", p50, 500),
             ("Barge-in stop", st["barge"][1] if st["barge"] else None, 150)]
    x = 600
    for name, v, good in tiles:
        dr.rounded_rectangle((x, 56, x + 210, 126), 8, fill=PANEL, outline=LINE)
        dr.text((x + 12, 64), name, font=F["s"], fill=MUTED)
        col = MUTED if v is None else (GREEN if v < good else YELLOW if v < good * 1.6 else RED)
        dr.text((x + 12, 82), "–" if v is None else f"{v:.0f} ms", font=F["big"], fill=col)
        x += 225
    dr.text((600, 132), "TTFAB = user's last voiced sample → first agent audio byte at the client",
            font=F["s"], fill=MUTED)
    # transcript
    dr.rounded_rectangle((600, 154, 1260, 520), 8, fill=PANEL, outline=LINE)
    lines = []
    for who, txt, tag in st["log"][-8:]:
        col = {"you": (190, 214, 255), "agent": TXT, "sys": YELLOW}[who]
        wrapped = textwrap.wrap(txt, 70) or [""]
        lines.append((who, wrapped, col, tag))
    y = 512
    rendered = []
    for who, wr, col, tag in reversed(lines):
        hgt = 20 + 20 * len(wr) + (16 if tag else 0)
        y -= hgt + 6
        if y < 162:
            break
        rendered.append((y, who, wr, col, tag))
    for y, who, wr, col, tag in rendered:
        dr.text((616, y), "YOU" if who == "you" else "AGENT" if who == "agent" else "SYSTEM", font=F["s"], fill=MUTED)
        for j, line in enumerate(wr):
            dr.text((616, y + 16 + 20 * j), line, font=F["b"], fill=col)
        if tag:
            dr.text((616, y + 16 + 20 * len(wr)), "× interrupted · rest of answer discarded", font=F["s"], fill=RED)
    if st["partial"] and st["listening"]:
        dr.text((616, 526), f"hearing: {st['partial']}…", font=F["m"], fill=MUTED)
    # waveforms (last 8 s)
    wave(dr, mic, t, 560, "user mic", BLUE)
    wave(dr, play, t, 640, "agent audio (as played by client)", ORANGE)
    return np.asarray(im)


def badge(dr, x, y, text, col):
    w = dr.textlength(text, font=F["h"]) + 24
    dr.rounded_rectangle((x, y, x + w, y + 30), 14, fill=col)
    dr.text((x + 12, y + 6), text, font=F["h"], fill=(15, 17, 21))


def wave(dr, x, t, y, label, col, span=8.0, x0=600, x1=1260, hgt=60):
    dr.text((x0, y - 8), label, font=F["s"], fill=MUTED)
    n = x1 - x0
    end = int(t * SR)
    start = end - int(span * SR)
    mid = y + hgt // 2 + 6
    dr.line((x0, mid, x1, mid), fill=LINE)
    per = int(span * SR / n)
    for i in range(n):
        a = start + i * per
        if a < 0 or a + per > len(x):
            continue
        amp = float(np.abs(x[a:a + per]).max())
        hh = min(hgt / 2, amp * hgt * 0.9)
        if hh > 0.5:
            dr.line((x0 + i, mid - hh, x0 + i, mid + hh), fill=col)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reuse", action="store_true")
    ap.add_argument("--port", type=int, default=8791)
    a = ap.parse_args()
    cache = OUT / "_session.pkl"
    if a.reuse and cache.exists():
        d = pickle.load(open(cache, "rb"))
    else:
        p = start_server({}, a.port)
        try:
            d = asyncio.run(record(a.port))
        finally:
            p.terminate()
            p.wait(10)
        pickle.dump(d, open(cache, "wb"))
        json.dump(d["res"], open(OUT / "demo_session_results.json", "w"), indent=1)
    render(d, OUT / "demo.mp4")
    print("wrote", OUT / "demo.mp4")


if __name__ == "__main__":
    sys.exit(main())
