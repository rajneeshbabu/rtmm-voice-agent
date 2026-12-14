"""A stand-in Ollama server for offline tests and benchmarks.

Speaks the real /api/chat protocol (NDJSON streaming, `think`, `keep_alive`,
`options.num_predict`, base64 `images`) and models the one property prefix
warming depends on: a KV prefix cache. A request whose system prompt + history +
images match the previous request's pays `warm_ms` before its first token; any
other request pays `cold_ms` (vision encode + prefill). Requests are served one
at a time, like OLLAMA_NUM_PARALLEL=1. Answers are grounded on the images it
receives (OpenCV describer + the mock's answer logic), so accuracy still counts.

The timing constants are ASSUMPTIONS for a 2B VLM on an Apple-silicon laptop,
not measurements; `python -m bench.vlm_probe` measures the real numbers on your
machine.

    python -m bench.fake_ollama --port 11434 --cold-ms 450 --warm-ms 70
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import json
from types import SimpleNamespace

import cv2
import numpy as np
from aiohttp import web

from agent.llm.base import TurnInput
from agent.llm.mock import answer
from agent.vision import grounder


class FakeOllama:
    def __init__(self, cold_ms=450.0, warm_ms=70.0, tok_per_s=60.0, reject_think=False):
        self.cold, self.warm, self.tps = cold_ms / 1000, warm_ms / 1000, tok_per_s
        self.reject_think = reject_think
        self.cached: str | None = None
        self.lock = asyncio.Lock()
        self.log: list[dict] = []
        self.last_intent = None

    @staticmethod
    def prefix_key(body: dict) -> str:
        msgs = body["messages"]
        last = dict(msgs[-1])
        last["content"] = ""                      # the question is not part of the prefix
        return hashlib.sha1(json.dumps([body.get("options", {}).get("num_ctx"), msgs[:-1], last],
                                       sort_keys=True).encode()).hexdigest()

    def _ground(self, body: dict):
        imgs = body["messages"][-1].get("images") or []
        kfs = []
        for b in imgs:
            bgr = cv2.imdecode(np.frombuffer(base64.b64decode(b), np.uint8), cv2.IMREAD_COLOR)
            kfs.append(SimpleNamespace(facts=grounder.analyse(bgr)))
        return kfs

    async def chat(self, request: web.Request) -> web.StreamResponse:
        body = await request.json()
        if self.reject_think and "think" in body:
            return web.json_response({"error": f'"{body["model"]}" does not support thinking'}, status=400)
        n_pred = body.get("options", {}).get("num_predict", 128)
        key = self.prefix_key(body)
        text = body["messages"][-1].get("content", "")
        async with self.lock:
            hit = key == self.cached
            await asyncio.sleep(self.warm if hit else self.cold)
            self.cached = key
            self.log.append({"hit": hit, "num_predict": n_pred, "text": text,
                             "images": len(body["messages"][-1].get("images") or [])})
            if not body.get("stream", True):
                return web.json_response({"model": body["model"], "done": True,
                                          "message": {"role": "assistant", "content": "."}})
            kfs = self._ground(body)
            hist = [m for m in body["messages"][1:-1]]
            intent, reply = answer(text, TurnInput(text, kfs, [], hist), self.last_intent)
            self.last_intent = intent
            resp = web.StreamResponse(headers={"Content-Type": "application/x-ndjson"})
            await resp.prepare(request)
            toks = [w + " " for w in reply.split(" ")][:n_pred]
            for i, tk in enumerate(toks):
                if i:
                    await asyncio.sleep(1.3 / self.tps)
                await resp.write(json.dumps({"message": {"role": "assistant", "content": tk},
                                             "done": False}).encode() + b"\n")
            await resp.write(json.dumps({"message": {"role": "assistant", "content": ""},
                                         "done": True}).encode() + b"\n")
            await resp.write_eof()
            return resp

    # ---------------------------------------------------------------- vLLM-style route
    async def chat_openai(self, request: web.Request) -> web.StreamResponse:
        """OpenAI-compatible /v1/chat/completions, as served by vLLM with
        --enable-prefix-caching: same prefix-cache model, SSE streaming."""
        body = await request.json()
        msgs = body["messages"]
        last = msgs[-1]
        parts = last["content"] if isinstance(last["content"], list) else [{"type": "text", "text": last["content"]}]
        text = " ".join(p.get("text", "") for p in parts if p.get("type") == "text").strip()
        imgs = [p["image_url"]["url"].split(",", 1)[1] for p in parts if p.get("type") == "image_url"]
        prefix = [p for p in parts if p.get("type") != "text"]
        key = hashlib.sha1(json.dumps([msgs[:-1], prefix], sort_keys=True).encode()).hexdigest()
        n_pred = body.get("max_tokens", 128)
        async with self.lock:
            hit = key == self.cached
            await asyncio.sleep(self.warm if hit else self.cold)
            self.cached = key
            self.log.append({"hit": hit, "num_predict": n_pred, "text": text, "images": len(imgs)})
            if not body.get("stream"):
                return web.json_response({"choices": [{"message": {"role": "assistant", "content": "."}}]})
            fake = {"messages": [{"images": imgs}]}
            kfs = self._ground(fake)
            intent, reply = answer(text, TurnInput(text, kfs, [], msgs[1:-1]), self.last_intent)
            self.last_intent = intent
            resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await resp.prepare(request)
            for i, tk in enumerate([w + " " for w in reply.split(" ")][:n_pred]):
                if i:
                    await asyncio.sleep(1.3 / self.tps)
                await resp.write(b"data: " + json.dumps({"choices": [{"delta": {"content": tk}}]}).encode() + b"\n\n")
            await resp.write(b"data: [DONE]\n\n")
            await resp.write_eof()
            return resp

    def app(self) -> web.Application:
        a = web.Application()
        a.router.add_post("/api/chat", self.chat)
        a.router.add_post("/v1/chat/completions", self.chat_openai)

        async def models(_):
            return web.json_response({"object": "list", "data": [{"id": "fake"}]})
        a.router.add_get("/v1/models", models)
        async def version(_):
            return web.json_response({"version": "fake"})
        a.router.add_get("/api/version", version)
        return a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=11434)
    ap.add_argument("--cold-ms", type=float, default=450)
    ap.add_argument("--warm-ms", type=float, default=70)
    ap.add_argument("--tok-per-s", type=float, default=60)
    a = ap.parse_args()
    web.run_app(FakeOllama(a.cold_ms, a.warm_ms, a.tok_per_s).app(), host="127.0.0.1", port=a.port)


if __name__ == "__main__":
    main()
