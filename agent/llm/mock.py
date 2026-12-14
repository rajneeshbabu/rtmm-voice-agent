"""GroundedMockVLM - an offline, deterministic stand-in for a streaming VLM.

It does real *grounding* (answers are computed from the structured facts of the
images the visual buffer actually selected for this turn), but the *timing* is
simulated: time-to-first-token and decode rate are configurable, defaulting to
values typical of hosted "flash/mini" VLMs or a 3-7B VLM on a single GPU
(TTFT 180 ms, 60 tok/s). Every benchmark that uses it says so.

This lets us measure everything we *do* control - transport, VAD, endpointing,
ASR, frame selection, chunking, TTS, cancellation - with the model latency held
fixed and visible, and score visual-verbal accuracy on scripted scenes.
"""
from __future__ import annotations

import asyncio
import re
from typing import AsyncIterator

from .base import TurnInput

COLORS = ["red", "orange", "yellow", "green", "blue", "purple"]
SHAPES = {"circle": "circle", "ball": "circle", "round": "circle", "dot": "circle",
          "square": "square", "box": "square", "rectangle": "square", "block": "square",
          "triangle": "triangle"}
NUM = ["no", "one", "two", "three", "four", "five", "six", "seven", "eight"]


def _find(words, vocab):
    for w in words:
        w = w.rstrip("s") if w.rstrip("s") in vocab else w
        if w in vocab:
            return vocab[w] if isinstance(vocab, dict) else w
    return None


def _subject(objs, words):
    shape = _find(words, SHAPES)
    color = _find(words, COLORS)
    cands = [o for o in objs if (shape is None or o["shape"] == shape)
             and (color is None or o["color"] == color)]
    return cands, shape, color


def answer(text: str, turn: TurnInput, prev_intent: str | None) -> tuple[str, str]:
    words = re.findall(r"[a-z']+", text.lower())
    t = " ".join(words)
    latest = turn.images[-1].facts if turn.images else {"objects": [], "summary": "nothing"}
    objs = latest["objects"]
    intent = ("count" if "how many" in t else
              "change" if any(k in t for k in ("chang", "different", "just happen", "moved")) else
              "color" if "color" in t or "colour" in t else
              "where" if "where" in t else
              "shape" if "shape" in t or "what kind" in t else
              "describe" if any(k in t for k in ("see", "describe", "look", "front", "show")) else
              None)
    if intent is None and prev_intent and (_find(words, SHAPES) or _find(words, COLORS)):
        intent = prev_intent  # elliptical follow-up: "and the square?"
    intent = intent or "describe"
    cands, shape, color = _subject(objs, words)

    if intent == "count":
        sub = [o for o in objs if (shape is None or o["shape"] == shape) and (color is None or o["color"] == color)]
        n = len(sub)
        what = f"{color + ' ' if color else ''}{shape or 'object'}{'' if n == 1 else 's'}"
        detail = ", ".join(f"a {o['color']} {o['shape']}" for o in sub)
        return intent, (f"I can see {NUM[min(n, 8)]} {what}" + (f": {detail}." if n else "."))
    if intent == "change":
        if len(turn.images) < 2:
            return intent, f"Nothing major has changed. I still see {latest['summary'].replace(';', ',')}."
        before = {(o["color"], o["shape"]) for o in turn.images[0].facts["objects"]}
        after = {(o["color"], o["shape"]) for o in objs}
        added, removed = after - before, before - after
        parts = []
        if added:
            parts.append("a " + " and a ".join(f"{c} {s}" for c, s in added) + " appeared")
        if removed:
            parts.append("the " + " and the ".join(f"{c} {s}" for c, s in removed) + " went away")
        if not parts:
            parts.append("the objects moved around")
        return intent, ("Compared with a moment ago, " + ", and ".join(parts) + ".")
    if not cands:
        what = " ".join(x for x in (color, shape) if x) or "that"
        return intent, f"I don't see a {what} right now. I see {latest['summary'].replace(';', ',')}."
    o = cands[0]
    if intent == "color":
        return intent, f"The {o['shape']} is {o['color']}, on the {o['position']} side."
    if intent == "where":
        return intent, f"The {o['color']} {o['shape']} is on the {o['position']} of the frame."
    if intent == "shape":
        return intent, f"The {o['color']} object is a {o['shape']}, on the {o['position']}."
    listing = ", ".join(f"a {x['color']} {x['shape']} on the {x['position']}" for x in objs)
    return intent, f"I can see {listing}."


class GroundedMockVLM:
    name = "mock-grounded"

    def __init__(self, ttft_ms: float = 180.0, tok_per_s: float = 60.0):
        self.ttft, self.tps = ttft_ms / 1000, tok_per_s
        self.last_intent: str | None = None

    async def stream(self, turn: TurnInput) -> AsyncIterator[str]:
        intent, text = answer(turn.text, turn, self.last_intent)
        self.last_intent = intent
        await asyncio.sleep(self.ttft)
        # ~1.3 tokens per word: emit word pieces at the configured token rate
        toks = re.findall(r"\S+\s*", text)
        for i, tk in enumerate(toks):
            if i:
                await asyncio.sleep(1.3 / self.tps)
            yield tk
