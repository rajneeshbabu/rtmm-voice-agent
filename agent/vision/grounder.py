"""Lightweight classical scene analyser (OpenCV).

Used for two things:
1. Cheap *structured visual memory*: each keyframe gets a short text description
   ("red circle left; blue square center") that is kept in conversation context
   instead of the image itself, so old frames cost ~15 tokens instead of ~200.
2. Perception for the offline `GroundedMockVLM`, so the full pipeline (including
   whether the *right frame* reached the model) can be scored without a GPU/API.

It is deliberately simple: saturated-colour blobs + polygon approximation.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import cv2
import numpy as np

# hue ranges on OpenCV's 0..180 scale
HUES = [("red", 0, 8), ("orange", 9, 20), ("yellow", 21, 34), ("green", 35, 85),
        ("blue", 86, 128), ("purple", 129, 160), ("red", 161, 180)]


def hue_name(h: float) -> str:
    for name, lo, hi in HUES:
        if lo <= h <= hi:
            return name
    return "red"


@dataclass
class SceneObject:
    color: str
    shape: str
    x: float      # centre, normalised 0..1
    y: float
    area: float   # fraction of frame

    @property
    def position(self) -> str:
        h = "left" if self.x < 0.36 else "right" if self.x > 0.64 else "center"
        v = "top" if self.y < 0.33 else "bottom" if self.y > 0.67 else ""
        return f"{v} {h}".strip() if v and h != "center" else (v or h)

    def phrase(self) -> str:
        return f"{self.color} {self.shape} {self.position}"


def analyse(bgr: np.ndarray, min_area: float = 0.004) -> dict:
    h, w = bgr.shape[:2]
    hsv = cv2.cvtColor(cv2.GaussianBlur(bgr, (5, 5), 0), cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (0, 110, 70), (180, 255, 255))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, labels, stats, cents = cv2.connectedComponentsWithStats(mask)
    objs: list[SceneObject] = []
    for i in range(1, n):
        area = stats[i, cv2.CC_STAT_AREA] / (h * w)
        if area < min_area:
            continue
        comp = (labels == i).astype(np.uint8)
        cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        c = max(cnts, key=cv2.contourArea)
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.04 * peri, True)
        circ = 4 * np.pi * cv2.contourArea(c) / (peri * peri + 1e-6)
        k = len(approx)
        shape = "triangle" if k == 3 else "square" if k == 4 else "circle" if circ > 0.78 else "shape"
        hue = float(np.median(hsv[..., 0][labels == i]))
        objs.append(SceneObject(hue_name(hue), shape, cents[i][0] / w, cents[i][1] / h, area))
    objs.sort(key=lambda o: o.x)
    brightness = float(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).mean() / 255)
    return {
        "objects": [asdict(o) | {"position": o.position} for o in objs],
        "summary": "; ".join(o.phrase() for o in objs) or "no distinct coloured objects",
        "brightness": round(brightness, 3),
    }
