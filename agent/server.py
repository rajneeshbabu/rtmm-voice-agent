"""aiohttp server: serves the browser client and the /ws media endpoint.

    python -m agent.server            # http://localhost:8765
"""
from __future__ import annotations

import asyncio
import json
import logging

from aiohttp import WSMsgType, web

from .config import ROOT, Config
from .models import Models
from .session import Session

log = logging.getLogger("rtmm.server")

CFG = web.AppKey("cfg", Config)
MODELS = web.AppKey("models", Models)
SESSIONS = web.AppKey("sessions", set)


async def ws_handler(request: web.Request) -> web.WebSocketResponse:
    app = request.app
    ws = web.WebSocketResponse(heartbeat=app[CFG].heartbeat_s, max_msg_size=4 * 1024 * 1024,
                               compress=False)
    await ws.prepare(request)
    s = Session(ws, app[CFG], app[MODELS])
    app[SESSIONS].add(s)
    s.start()
    await s.out.send_json({"type": "hello", "session": s.sid,
                           "audio_in_rate": app[CFG].audio_in_rate,
                           "audio_out_rate": app[MODELS].tts.sample_rate,
                           "llm": getattr(s.llm, "name", "?")})
    log.info("session %s connected from %s", s.sid, request.remote)
    try:
        async for msg in ws:
            if msg.type == WSMsgType.BINARY:
                try:
                    s.on_binary(msg.data)
                except ValueError as e:
                    log.warning("bad packet: %s", e)
            elif msg.type == WSMsgType.TEXT:
                try:
                    await s.on_text(json.loads(msg.data))
                except json.JSONDecodeError:
                    pass
            elif msg.type == WSMsgType.ERROR:
                log.warning("ws error %s", ws.exception())
    finally:
        await s.close()
        app[SESSIONS].discard(s)
        log.info("session %s closed", s.sid)
    return ws


async def health(request):
    return web.json_response({"ok": True, "sessions": len(request.app[SESSIONS])})


async def index(request):
    return web.FileResponse(ROOT / "client" / "index.html")


def make_app(cfg: Config | None = None, models: Models | None = None) -> web.Application:
    cfg = cfg or Config.from_env()
    app = web.Application()
    app[CFG] = cfg
    app[MODELS] = models or Models(cfg)
    app[SESSIONS] = set()
    app.router.add_get("/", index)
    app.router.add_get("/ws", ws_handler)
    app.router.add_get("/health", health)
    app.router.add_static("/client/", ROOT / "client")

    async def _warm(app):
        await app[MODELS].async_warmup()
    app.on_startup.append(_warm)
    return app


def main() -> None:
    cfg = Config.from_env()
    logging.basicConfig(level=cfg.log_level, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    web.run_app(make_app(cfg), host=cfg.host, port=cfg.port)


if __name__ == "__main__":
    main()
