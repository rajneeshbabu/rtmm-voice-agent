"""Streaming client for any OpenAI-compatible chat endpoint with image input.

Works unchanged against: OpenAI (gpt-4o / gpt-4o-mini / gpt-4.1-*), Google Gemini's
OpenAI-compatible endpoint, vLLM / SGLang serving Qwen2.5-VL, Ollama (llava, qwen2.5vl),
LM Studio, etc. Configure with RTMM_OPENAI_BASE_URL / RTMM_OPENAI_MODEL /
RTMM_OPENAI_API_KEY and RTMM_LLM_BACKEND=openai.

A single aiohttp session is kept open (HTTP keep-alive + TLS reuse), which matters:
a fresh TLS handshake alone can cost 100-200 ms of the 500 ms budget.
"""
from __future__ import annotations

import json
from typing import AsyncIterator

import aiohttp

from .base import TurnInput, build_messages
from .prewarm import PrewarmMixin


class OpenAICompatVLM(PrewarmMixin):
    """`prewarm=True` for self-hosted servers with automatic prefix caching (vLLM
    `--enable-prefix-caching`, SGLang): the image is prefilled while the user talks.
    Leave it off for hosted APIs, where a warm-up request is just a paid duplicate."""

    def __init__(self, base_url: str, model: str, api_key: str, max_tokens: int = 80,
                 reasoning_effort: str = "", prewarm: bool = False):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model, self.key, self.max_tokens = model, api_key, max_tokens
        self.reasoning_effort = reasoning_effort
        self.name = f"openai-compat:{model}"
        self.supports_prewarm = prewarm
        self._init_prewarm()
        self._session: aiohttp.ClientSession | None = None

    async def _sess(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=30, sock_connect=5),
                connector=aiohttp.TCPConnector(limit=16, keepalive_timeout=60))
        return self._session

    async def warmup(self) -> None:
        """Open the connection pool before the first user turn."""
        s = await self._sess()
        try:
            async with s.get(self.url.rsplit("/chat", 1)[0] + "/models",
                             headers={"Authorization": f"Bearer {self.key}"}) as r:
                await r.read()
        except Exception:
            pass

    def _payload(self, turn: TurnInput, stream: bool, max_tokens: int) -> dict:
        # identical except for the question and max_tokens, so the prefix is shared
        return {"model": self.model, "messages": build_messages(turn), "stream": stream,
                "max_tokens": max_tokens, "temperature": 0.3}

    async def _warm_request(self, turn: TurnInput) -> None:
        s = await self._sess()
        async with s.post(self.url, json=self._payload(turn, False, 1),
                          headers={"Authorization": f"Bearer {self.key}"}) as r:
            await r.read()

    async def stream(self, turn: TurnInput) -> AsyncIterator[str]:
        body = self._payload(turn, True, self.max_tokens)
        if self.reasoning_effort:          # e.g. Gemini: "low" (3.x) or "none" (2.5)
            body["reasoning_effort"] = self.reasoning_effort
        s = await self._sess()
        async with s.post(self.url, json=body, headers={"Authorization": f"Bearer {self.key}"}) as r:
            r.raise_for_status()
            async for raw in r.content:
                line = raw.decode().strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    delta = json.loads(data)["choices"][0]["delta"].get("content")
                except (KeyError, IndexError, json.JSONDecodeError):
                    continue
                if delta:
                    yield delta

    async def close(self) -> None:
        if self._session:
            await self._session.close()
