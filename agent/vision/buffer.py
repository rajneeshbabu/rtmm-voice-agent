"""Dynamic visual buffer (Phase 2).

Cost model per incoming frame
-----------------------------
1. *Every* frame: JPEG decoded at 1/8 scale straight from the DCT coefficients
   (cv2.IMREAD_REDUCED_COLOR_8 - no full decode), blurred, resized to 80x60.
   Compared with the last *keyframe* (so slow drifts accumulate) using
     - changed-pixel fraction in colour (catches colour changes that keep
       luminance), with gain normalisation + morphological opening against
       sensor noise, flicker and hand-held jitter;
     - 64-bit dHash Hamming distance, only as a coarse scene-cut trigger.
2. Only frames that pass the gate (real semantic change, debounced, or a periodic
   heartbeat) are fully decoded, resized to the VLM resolution, re-encoded and
   analysed into a short text description. This work happens *while the user is
   still talking*, so it is never on the response critical path.

At query time `select_for_turn()` returns at most `max_images` pre-encoded images
(freshest view + the most different recent keyframe) plus one-line text summaries
of older keyframes. Image token cost is estimated with the Qwen2-VL rule
(one token per 28x28 merged patch) so budgets can be compared with naive baselines.
"""
from __future__ import annotations

import base64
import math
import time
from collections import deque
from dataclasses import dataclass, field

import cv2
import numpy as np

from . import grounder

RECENT_CHANGE_MS = 8000


def dhash(gray: np.ndarray) -> int:
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return int(sum(1 << i for i, b in enumerate(bits) if b))


def hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def image_tokens(w: int, h: int, patch: int = 28) -> int:
    return math.ceil(w / patch) * math.ceil(h / patch)


@dataclass
class Keyframe:
    ts_ms: float              # client capture time
    reason: str               # change | heartbeat | first | query
    jpeg: bytes               # VLM-resolution JPEG
    b64: str
    width: int
    height: int
    tokens: int
    facts: dict
    thumb: np.ndarray = field(repr=False, default=None)
    hash: int = 0
    score: float = 0.0


@dataclass
class VisionStats:
    frames_in: int = 0
    frames_dropped: int = 0     # dropped by transport backpressure (latest-wins queue)
    frames_gated: int = 0       # cheap-path only
    keyframes: int = 0
    gate_ms: float = 0.0
    keyframe_ms: float = 0.0
    src_w: int = 0
    src_h: int = 0

    def to_dict(self) -> dict:
        n = max(self.frames_in, 1)
        return {
            "frames_in": self.frames_in, "frames_dropped": self.frames_dropped,
            "frames_gated": self.frames_gated, "keyframes": self.keyframes,
            "keyframe_rate": round(self.keyframes / n, 4),
            "gate_ms_avg": round(self.gate_ms / n, 3),
            "keyframe_ms_avg": round(self.keyframe_ms / max(self.keyframes, 1), 3),
            "src_size": [self.src_w, self.src_h],
        }


class VisualBuffer:
    def __init__(self, cfg):
        self.cfg = cfg
        self.ring: deque[Keyframe] = deque(maxlen=cfg.keyframe_ring)
        self.stats = VisionStats()
        self.latest_jpeg: bytes | None = None
        self.latest_ts = 0.0
        self.latest_thumb: np.ndarray | None = None
        self.latest_hash = 0
        self._last_key_ts = -1e12

    # ---- cheap path ----------------------------------------------------
    def _thumb(self, jpeg: bytes) -> np.ndarray:
        """1/8-scale colour decode straight from the DCT (no full decode)."""
        arr = np.frombuffer(jpeg, np.uint8)
        g = cv2.imdecode(arr, cv2.IMREAD_REDUCED_COLOR_8)
        if g is None:
            raise ValueError("bad jpeg")
        g = cv2.resize(g, (self.cfg.thumb_w, self.cfg.thumb_h), interpolation=cv2.INTER_AREA)
        return cv2.GaussianBlur(g, (3, 3), 0)

    def change_score(self, a: np.ndarray, b: np.ndarray) -> float:
        """Fraction of thumbnail pixels that changed colour, after per-channel gain
        normalisation (auto-exposure / flicker) and a 3x3 opening that removes
        isolated pixels and 1-px edge shimmer from hand-held jitter."""
        a = a.astype(np.float32)
        b = b.astype(np.float32)
        a *= (b.mean((0, 1)) + 1) / (a.mean((0, 1)) + 1)
        diff = np.abs(a - b).sum(-1) > 60
        diff = cv2.morphologyEx(diff.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        return float(diff.mean())

    def ingest(self, jpeg: bytes, ts_ms: float) -> Keyframe | None:
        """Called from a worker thread for every frame. Returns a new keyframe or None."""
        t0 = time.perf_counter()
        self.stats.frames_in += 1
        thumb = self._thumb(jpeg)
        h = dhash(cv2.cvtColor(thumb, cv2.COLOR_BGR2GRAY))
        self.latest_jpeg, self.latest_ts, self.latest_thumb, self.latest_hash = jpeg, ts_ms, thumb, h

        last = self.ring[-1] if self.ring else None
        reason, score = None, 0.0
        if last is None:
            reason = "first"
        else:
            score = self.change_score(thumb, last.thumb)
            gap = ts_ms - self._last_key_ts
            changed = score >= self.cfg.change_threshold or hamming(h, last.hash) >= self.cfg.hash_distance
            if changed and gap >= self.cfg.min_keyframe_gap_ms:
                reason = "change"
            elif gap >= self.cfg.heartbeat_keyframe_ms:
                reason = "heartbeat"
        self.stats.gate_ms += (time.perf_counter() - t0) * 1000
        if reason is None:
            self.stats.frames_gated += 1
            return None
        return self._make_keyframe(jpeg, ts_ms, reason, thumb, h, score)

    # ---- expensive path -------------------------------------------------
    def _make_keyframe(self, jpeg, ts_ms, reason, thumb, h, score) -> Keyframe:
        t0 = time.perf_counter()
        bgr = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        self.stats.src_h, self.stats.src_w = bgr.shape[:2]
        side = self.cfg.vlm_image_side
        s = min(1.0, side / max(bgr.shape[:2]))
        # snap to the VLM patch grid so no tokens are wasted on padding
        p = self.cfg.vlm_patch
        w = max(p, int(bgr.shape[1] * s) // p * p)
        hh = max(p, int(bgr.shape[0] * s) // p * p)
        img = cv2.resize(bgr, (w, hh), interpolation=cv2.INTER_AREA)
        ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
        facts = grounder.analyse(img)
        kf = Keyframe(ts_ms, reason, enc.tobytes(), base64.b64encode(enc.tobytes()).decode(),
                      w, hh, image_tokens(w, hh, p), facts, thumb, h, score)
        self.ring.append(kf)
        self._last_key_ts = ts_ms
        self.stats.keyframes += 1
        self.stats.keyframe_ms += (time.perf_counter() - t0) * 1000
        return kf

    def refresh_for_query(self, strict: bool = False) -> Keyframe | None:
        """If the newest raw frame differs from the newest keyframe (change happened
        inside the debounce window), promote it so the model sees the present.
        strict=True (warmed VLM prefix): promote only on a full-threshold change."""
        if self.latest_jpeg is None:
            return None
        last = self.ring[-1] if self.ring else None
        if last is not None and last.ts_ms >= self.latest_ts:
            return None
        if last is not None:
            sc = self.change_score(self.latest_thumb, last.thumb)
            need = self.cfg.change_threshold if strict else self.cfg.change_threshold / 2
            if sc < need and hamming(self.latest_hash, last.hash) < self.cfg.hash_distance:
                return None
        else:
            sc = 0.0
        return self._make_keyframe(self.latest_jpeg, self.latest_ts, "query",
                                   self.latest_thumb, self.latest_hash, sc)

    def select_for_turn(self, max_images: int | None = None, notes: bool = True) -> dict:
        max_images = max_images or self.cfg.max_images_per_turn
        frames = list(self.ring)
        if not frames:
            return {"images": [], "memory": [], "tokens": 0}
        chosen = [frames[-1]]
        recent = [k for k in frames[:-1] if frames[-1].ts_ms - k.ts_ms <= RECENT_CHANGE_MS]
        if max_images > 1 and recent:
            # a "before" image only if the scene changed recently (enables "what changed?");
            # otherwise older context travels as cheap text notes
            cand = max(recent, key=lambda k: self.change_score(k.thumb, frames[-1].thumb))
            if self.change_score(cand.thumb, frames[-1].thumb) >= self.cfg.change_threshold:
                chosen.insert(0, cand)
        # text notes from the OpenCV describer only help the offline mock; a real VLM
        # gets images only (the describer's colour blobs would mislead it)
        memory = [{"t": round((k.ts_ms - frames[-1].ts_ms) / 1000, 1), "summary": k.facts["summary"]}
                  for k in frames if k not in chosen] if notes else []
        mem_tokens = sum(len(m["summary"].split()) * 2 for m in memory)
        return {"images": chosen, "memory": memory,
                "tokens": sum(k.tokens for k in chosen) + mem_tokens}
