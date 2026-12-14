"""Local VLM through Ollama's native API, with KV-cache *prefix warming*.

Why native /api/chat instead of the OpenAI-compatible route: it exposes `think`
(thinking models must not spend their first tokens reasoning), `keep_alive`
(the model must stay resident) and identical `options` between requests, which
is what lets the runner reuse its KV cache.

Prefix warming
--------------
A VLM's time-to-first-token is dominated by prefill: system prompt + history +
image tokens (plus the vision-encoder pass). None of that depends on the question.
So while the user is still talking, the session calls `prewarm()` with the
conversation so far and the current keyframe(s) and an *empty* question; Ollama
prefills it (num_predict=1) and keeps the KV cache. When the real request
arrives, its prompt shares that prefix token for token, and only the question's
few tokens are left to prefill.

To keep the prefix identical: same system prompt, same history slice, images
placed before the question text, and the *same options* (a different num_ctx
would even reload the model).
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import time
from typing import AsyncIterator

import aiohttp

from .base import TurnInput, system_prompt, user_text
from .prewarm import PrewarmMixin

log = logging.getLogger("rtmm.ollama")


class OllamaVLM(PrewarmMixin):
    def __init__(self, base_url: str = "http://localhost:11434", model: str = "qwen3-vl:2b-instruct",
                 keep_alive: str = "30m", num_ctx: int = 4096, max_tokens: int = 80,
                 temperature: float = 0.2):
        self.url = base_url.rstrip("/") + "/api/chat"
        self.model = model
        self.name = f"ollama:{model}"
        self.keep_alive, self.max_tokens = keep_alive, max_tokens
        self.options = {"num_ctx": num_ctx, "temperature": temperature}
        self.think: bool | None = False          # None once the model said it can't think
        self._session: aiohttp.ClientSession | None = None
        self._init_prewarm()
        self._warned_thinking = False

    async def _sess(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=120, sock_connect=5),
                connector=aiohttp.TCPConnector(limit=8, keepalive_timeout=300))
        return self._session

    # ---------------------------------------------------------------- prompt
    def messages(self, turn: TurnInput) -> list[dict]:
        msgs = [{"role": "system", "content": system_prompt(notes=False)}]
        msgs += [{"role": m["role"], "content": m["content"]} for m in turn.history]
        user = {"role": "user", "content": user_text(turn)}
        if turn.images:
            user["images"] = [k.b64 for k in turn.images]
        msgs.append(user)
        return msgs

    def _body(self, turn: TurnInput, stream: bool, num_predict: int) -> dict:
        body = {"model": self.model, "messages": self.messages(turn), "stream": stream,
                "keep_alive": self.keep_alive,
                "options": {**self.options, "num_predict": num_predict}}
        if self.think is not None:
            body["think"] = self.think
        return body

    async def _post(self, body: dict):
        s = await self._sess()
        r = await s.post(self.url, json=body)
        if r.status == 400 and "think" in body:
            txt = await r.text()
            if "think" in txt.lower():
                log.info("model %s does not take a `think` flag; retrying without it", self.model)
                self.think = None
                body.pop("think")
                r.release()
                r = await s.post(self.url, json=body)
        if r.status >= 400:
            txt = await r.text()
            r.release()
            raise RuntimeError(f"ollama {r.status}: {txt[:300]}")
        return r

    # ---------------------------------------------------------------- warm-up
    async def warmup(self) -> None:
        """Load the model into memory before the first user turn."""
        t0 = time.perf_counter()
        r = await self._post(self._body(TurnInput("hi"), False, 1))
        await r.read()
        log.info("ollama %s loaded in %.0f ms", self.model, (time.perf_counter() - t0) * 1000)

    async def _warm_request(self, turn: TurnInput) -> None:
        r = await self._post(self._body(turn, False, 1))
        await r.read()

    # ---------------------------------------------------------------- generate
    async def stream(self, turn: TurnInput) -> AsyncIterator[str]:
        r = await self._post(self._body(turn, True, self.max_tokens))
        try:
            async for raw in r.content:
                line = raw.strip()
                if not line:
                    continue
                msg = json.loads(line)
                if msg.get("error"):
                    raise RuntimeError(msg["error"])
                if (msg.get("message") or {}).get("thinking") and not self._warned_thinking:
                    self._warned_thinking = True
                    log.warning("%s is a THINKING model: it reasons silently before answering, which "
                                "adds seconds to every reply. Use an '-instruct' tag, e.g. "
                                "qwen3-vl:2b-instruct", self.model)
                tok = (msg.get("message") or {}).get("content")
                if tok:
                    yield tok
                if msg.get("done"):
                    break
        finally:
            r.release()      # closing early aborts generation server-side (barge-in)

    async def close(self) -> None:
        if self._session:
            await self._session.close()
