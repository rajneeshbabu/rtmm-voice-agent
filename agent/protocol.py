"""Wire protocol (WebSocket).

Binary frames carry media, text frames carry JSON control/telemetry.

Binary header (little endian, 13 bytes):
    u8   kind      1=audio_in (PCM16 mono), 2=video_in (JPEG), 3=audio_out (PCM16 mono)
    u32  seq       per-kind sequence number (gap detection)
    f64  ts_ms     sender clock in ms (client: performance.now()+timeOrigin; server: time.time()*1000)
then payload. audio_out additionally carries u32 turn_id right after the header, so
the client can drop stale packets of a cancelled turn without a round-trip.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass

AUDIO_IN, VIDEO_IN, AUDIO_OUT = 1, 2, 3
_HDR = struct.Struct("<BId")
_TURN = struct.Struct("<I")
HEADER_SIZE = _HDR.size  # 13


@dataclass(slots=True)
class MediaPacket:
    kind: int
    seq: int
    ts_ms: float
    payload: bytes
    turn_id: int = 0


def pack(kind: int, seq: int, ts_ms: float, payload: bytes, turn_id: int | None = None) -> bytes:
    head = _HDR.pack(kind, seq & 0xFFFFFFFF, ts_ms)
    if kind == AUDIO_OUT:
        head += _TURN.pack(turn_id or 0)
    return head + payload


def unpack(buf: bytes) -> MediaPacket:
    if len(buf) < HEADER_SIZE:
        raise ValueError(f"short packet ({len(buf)} bytes)")
    kind, seq, ts = _HDR.unpack_from(buf, 0)
    off = HEADER_SIZE
    turn_id = 0
    if kind == AUDIO_OUT:
        (turn_id,) = _TURN.unpack_from(buf, off)
        off += _TURN.size
    elif kind not in (AUDIO_IN, VIDEO_IN):
        raise ValueError(f"unknown packet kind {kind}")
    return MediaPacket(kind, seq, ts, bytes(buf[off:]), turn_id)
