"""Synthetic camera scene + scripted conversation used by the benchmarks and tests.

The scene imitates a webcam: textured background, sensor noise, slow auto-exposure
flicker and 1 px hand-held jitter (all of which a naive frame-differencing gate
would mistake for "change"), plus scripted *semantic* events - objects appearing,
changing colour, moving, disappearing.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field

import cv2
import numpy as np

W, H, FPS = 640, 480, 15
BGR = {"red": (40, 40, 220), "blue": (220, 90, 30), "green": (60, 180, 40),
       "yellow": (30, 220, 230), "purple": (180, 50, 140), "orange": (20, 130, 245)}


@dataclass
class Obj:
    name: str
    shape: str
    color: str
    x: float
    y: float
    size: float = 0.11


@dataclass
class Turn:
    at: float                       # seconds; when the user starts speaking
    text: str                       # what the simulated user says
    expect: list[str]               # all must appear in the answer (lower-case)
    interrupt: str | None = None    # barge-in utterance, spoken `interrupt_after` s after first audio
    interrupt_after: float = 0.7
    interrupt_expect: list[str] = field(default_factory=list)


# (time, op, args)
SCENE_EVENTS = [
    (0.0, "add", Obj("c", "circle", "red", 0.2, 0.5)),
    (0.0, "add", Obj("s", "square", "blue", 0.8, 0.5)),
    (8.0, "add", Obj("t", "triangle", "green", 0.5, 0.45)),
    (15.0, "color", ("c", "yellow")),
    (28.5, "move", ("s", 0.2, 0.5)),
    (28.5, "move", ("c", 0.8, 0.5)),
    (49.0, "remove", "t"),
]

# Questions are spaced so the agent normally finishes before the next one; the two
# scripted interruptions are the only intended barge-ins.
TURNS = [
    Turn(2.0, "what color is the circle", ["red"]),
    Turn(9.0, "how many objects do you see", ["three"]),
    Turn(16.6, "what color is the circle now", ["yellow"]),
    Turn(22.0, "and the square", ["blue"]),
    Turn(29.5, "where is the blue square", ["left"]),
    Turn(36.0, "describe what you see in front of you", ["yellow", "circle"],
         interrupt="stop how many triangles are there", interrupt_expect=["one"]),
    Turn(50.0, "what changed", ["triangle"]),
    Turn(56.0, "what shape is the yellow object", ["circle"]),
    Turn(62.0, "tell me everything you can see", ["blue"],
         interrupt="wait where is the circle", interrupt_expect=["right"]),
]
DURATION = 74.0


def state_at(t: float) -> list[Obj]:
    objs: dict[str, Obj] = {}
    for at, op, a in SCENE_EVENTS:
        if at > t:
            break
        if op == "add":
            objs[a.name] = copy.copy(a)
        elif op == "remove":
            objs.pop(a, None)
        elif op == "color":
            objs[a[0]].color = a[1]
        elif op == "move":
            objs[a[0]].x, objs[a[0]].y = a[1], a[2]
    return list(objs.values())


def change_times() -> list[float]:
    return sorted({at for at, *_ in SCENE_EVENTS if at > 0})


class Renderer:
    def __init__(self, seed: int = 0, noise: float = 5.0, jitter: bool = True, flicker: float = 0.04):
        self.rng = np.random.default_rng(seed)
        yy, xx = np.mgrid[0:H, 0:W]
        base = 150 + 40 * np.sin(xx / 90.0) * np.cos(yy / 70.0)
        bg = np.stack([base * 0.95, base, base * 1.05], -1)
        # faint desk / wall texture
        bg += self.rng.normal(0, 6, (H // 8, W // 8, 1)).repeat(8, 0).repeat(8, 1)
        self.bg = np.clip(bg, 0, 255).astype(np.float32)
        self.noise, self.jitter, self.flicker = noise, jitter, flicker
        # bank of pre-generated sensor-noise fields (keeps the simulator itself cheap)
        self.bank = [self.rng.normal(0, noise, (H, W, 3)).astype(np.float32) for _ in range(12)]
        self.k = 0

    def render(self, t: float) -> np.ndarray:
        img = self.bg.copy()
        for o in state_at(t):
            c = BGR[o.color]
            cx, cy, r = int(o.x * W), int(o.y * H), int(o.size * H)
            if o.shape == "circle":
                cv2.circle(img, (cx, cy), r, c, -1, cv2.LINE_AA)
            elif o.shape == "square":
                cv2.rectangle(img, (cx - r, cy - r), (cx + r, cy + r), c, -1, cv2.LINE_AA)
            elif o.shape == "triangle":
                pts = np.array([[cx, cy - r], [cx - r, cy + r], [cx + r, cy + r]], np.int32)
                cv2.fillPoly(img, [pts], c, cv2.LINE_AA)
        img *= 1 + self.flicker * np.sin(2 * np.pi * t / 3.0)            # auto-exposure drift
        self.k = (self.k + 1) % len(self.bank)
        img += self.bank[self.k]                                          # sensor noise
        out = np.clip(img, 0, 255).astype(np.uint8)
        if self.jitter:
            dx, dy = self.rng.integers(-1, 2, 2)
            out = np.roll(out, (int(dy), int(dx)), (0, 1))
        return out


def jpeg(img: np.ndarray, q: int = 70) -> bytes:
    return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])[1].tobytes()
