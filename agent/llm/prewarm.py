"""Shared prefix-warming logic for VLM backends with a KV prefix cache
(Ollama; vLLM / SGLang with automatic prefix caching).

While the user is still talking, the session hands over the conversation so far
and the current image(s) with an empty question. The backend prefills that
(1 output token) and keeps the KV cache, so the real request at end of turn only
prefills the question's few tokens.

Coalescing: an identical prefix is skipped; while a warm-up is in flight the
newest request waits as `pending` and runs when it finishes. In-flight work is
never cancelled: with a moving person in view keyframes can arrive every 250 ms,
faster than an image is encoded, and cancel-on-new would mean none completes.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import time

from .base import TurnInput

log = logging.getLogger("rtmm.prewarm")


class PrewarmMixin:
    supports_prewarm = True

    def _init_prewarm(self) -> None:
        self._warm_task: asyncio.Task | None = None
        self._warm_key: str | None = None
        self._pending: tuple[str, TurnInput] | None = None
        self.stats = {"prewarms": 0, "prewarm_ms_last": None, "prewarm_skipped": 0}

    async def _warm_request(self, turn: TurnInput) -> None:  # implemented by the backend
        raise NotImplementedError

    def prewarm(self, turn: TurnInput) -> None:
        key = hashlib.sha1(json.dumps([turn.history, [k.b64[:64] + str(len(k.b64)) for k in turn.images]],
                                      sort_keys=True).encode()).hexdigest()
        if key == self._warm_key or (self._pending and self._pending[0] == key):
            self.stats["prewarm_skipped"] += 1
            return
        job = (key, TurnInput("", turn.images, [], turn.history))
        if self._warm_task and not self._warm_task.done():
            self._pending = job
            return
        self._start_warm(job)

    def _start_warm(self, job) -> None:
        self._warm_key, turn = job
        self._pending = None
        self._warm_task = asyncio.create_task(self._do_prewarm(turn))

    async def _do_prewarm(self, turn: TurnInput) -> None:
        t0 = time.perf_counter()
        try:
            await self._warm_request(turn)
            self.stats["prewarms"] += 1
            self.stats["prewarm_ms_last"] = round((time.perf_counter() - t0) * 1000, 1)
        except asyncio.CancelledError:
            raise
        except Exception as e:  # warming is an optimisation, never an error path
            log.warning("prewarm failed: %r", e)
            self._warm_key = None
        finally:
            if self._pending is not None:
                self._start_warm(self._pending)

    async def wait_warm(self, timeout: float = 0.0) -> None:
        if self._warm_task and not self._warm_task.done() and timeout > 0:
            try:
                await asyncio.wait_for(asyncio.shield(self._warm_task), timeout)
            except asyncio.TimeoutError:
                pass
