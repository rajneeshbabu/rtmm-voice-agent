"""Drives the *real browser client* end to end in headless Chrome, with Chrome's
fake capture devices fed from the synthetic scene (Y4M) and a scripted mic track
(WAV). Verifies the full browser path - getUserMedia, AudioWorklets, canvas JPEG
capture, WebSocket protocol, playback - and saves screenshots.

    python -m demo.browser_check --url http://localhost:8765 --seconds 34
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import soundfile as sf

from bench import scene as S
from bench.sim_client import speech_clip

OUT = Path(__file__).resolve().parent / "browser"
QUESTIONS = [(3.0, "what color is the circle"), (16.0, "where is the blue square"),
             (23.0, "describe what you see in front of you"), (26.6, "wait where is the circle")]
TYPED = (9.0, "how many objects do you see")


def make_media(seconds: float):
    OUT.mkdir(exist_ok=True, parents=True)
    sr = 16000
    mic = np.random.default_rng(0).normal(0, 0.002, int(seconds * sr)).astype(np.float32)
    for at, text in QUESTIONS:
        c = speech_clip(text)
        a = int(at * sr)
        mic[a:a + len(c)] += c
    sf.write(OUT / "mic.wav", mic, sr, subtype="PCM_16")
    # 320x240 Y4M @15 fps (Chrome loops the file)
    r = S.Renderer(0)
    import cv2
    with open(OUT / "cam.y4m", "wb") as f:
        f.write(b"YUV4MPEG2 W320 H240 F15:1 Ip A1:1 C420jpeg\n")
        for i in range(int(seconds * 15)):
            # the scene timeline is compressed so changes happen inside the clip
            img = cv2.resize(r.render(i / 15 * 2.0), (320, 240), interpolation=cv2.INTER_AREA)
            yuv = cv2.cvtColor(img, cv2.COLOR_BGR2YUV_I420)
            f.write(b"FRAME\n" + yuv.tobytes())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8765")
    ap.add_argument("--seconds", type=float, default=34)
    a = ap.parse_args()
    make_media(a.seconds)
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        b = p.chromium.launch(executable_path="/usr/bin/google-chrome", headless=True, args=[
            "--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream",
            f"--use-file-for-fake-video-capture={OUT / 'cam.y4m'}",
            f"--use-file-for-fake-audio-capture={OUT / 'mic.wav'}%noloop",
            "--autoplay-policy=no-user-gesture-required"])
        ctx = b.new_context(viewport={"width": 1280, "height": 760}, accept_downloads=True)
        page = ctx.new_page()
        logs = []
        page.on("console", lambda m: logs.append(m.text))
        page.goto(a.url + "/?autostart=1")
        t0 = time.time()
        shots, typed = 0, False
        while time.time() - t0 < a.seconds:
            time.sleep(0.5)
            el = time.time() - t0
            if not typed and el > TYPED[0]:
                page.evaluate(f"() => window.__rtmm.sendText('{TYPED[1]}')")
                typed = True
            if int(el) in (14, 31) and shots < 2:
                page.screenshot(path=str(OUT / f"screenshot_{shots}.png"))
                shots += 1
        res = page.evaluate("() => ({ttfabs: window.__rtmm.ttfabs, log: [...document.querySelectorAll('.msg')].map(e => e.innerText)})")
        page.screenshot(path=str(OUT / "screenshot_final.png"))
        ctx.close()
        b.close()
    res["console"] = logs[-20:]
    json.dump(res, open(OUT / "browser_result.json", "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
