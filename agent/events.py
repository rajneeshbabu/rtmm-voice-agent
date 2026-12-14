"""Tiny in-process event bus.

Components never call each other directly: the audio front-end publishes
`speech_start` / `speculative` / `end_of_utterance`, the vision buffer publishes
`keyframe`, the turn runner publishes `llm_token`, `tts_chunk`, ... The session
orchestrator subscribes to the control events, and a telemetry subscriber mirrors
everything to the client UI and to the trace recorder.

Handlers are invoked in subscription order. Sync handlers run inline (used on the
barge-in hot path so that cancellation does not wait for a scheduler hop); async
handlers are awaited.
"""
from __future__ import annotations

import inspect
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

Handler = Callable[["Event"], Awaitable[None] | None]


def now_ms() -> float:
    return time.time() * 1000.0


@dataclass(slots=True)
class Event:
    type: str
    data: dict[str, Any] = field(default_factory=dict)
    ts_ms: float = field(default_factory=now_ms)

    def to_json(self) -> dict[str, Any]:
        return {"type": self.type, "ts_ms": round(self.ts_ms, 3), **self.data}


class EventBus:
    def __init__(self) -> None:
        self._subs: dict[str, list[Handler]] = defaultdict(list)

    def subscribe(self, etype: str, handler: Handler) -> None:
        """etype '*' receives every event."""
        self._subs[etype].append(handler)

    async def publish(self, etype: str, **data: Any) -> Event:
        ev = Event(etype, data)
        for h in (*self._subs.get(etype, ()), *self._subs.get("*", ())):
            r = h(ev)
            if inspect.isawaitable(r):
                await r
        return ev
