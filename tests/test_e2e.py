"""End-to-end: real server (real VAD/ASR/TTS, grounded mock VLM) + simulated client.
Takes ~20 s. Skipped automatically if the models are not downloaded."""
import asyncio
import socket

import pytest
from aiohttp import web

from agent.config import Config
from agent.models import ASR_DIR, TTS_DIR, VAD_PATH, Models
from agent.server import make_app
from bench import scene as S
from bench.sim_client import SimClient

pytestmark = pytest.mark.skipif(not (ASR_DIR.exists() and TTS_DIR.exists() and VAD_PATH.exists()),
                                reason="models not downloaded (run scripts/download_models.sh)")


def _port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def test_question_answer_and_bargein(tmp_path):
    async def go():
        cfg = Config(metrics_dir=str(tmp_path))
        app = make_app(cfg, Models(cfg))
        runner = web.AppRunner(app)
        await runner.setup()
        port = _port()
        await web.TCPSite(runner, "127.0.0.1", port).start()
        turns = [S.Turn(1.5, "what color is the circle", ["red"]),
                 S.Turn(7.0, "describe what you see in front of you", ["circle"],
                        interrupt="wait where is the circle", interrupt_expect=["left"])]
        c = SimClient(f"ws://127.0.0.1:{port}/ws", turns=turns, duration=15.0)
        res = await c.run()
        await runner.cleanup()
        return res

    res = asyncio.run(go())
    q = res["turns"][0]
    assert q["heard_as"].replace("colour", "color") == "what color is the circle"
    assert q["correct"]
    assert q["ttfab_client_ms"] < 1000            # generous: CI machines vary
    assert len(res["bargeins"]) == 1
    assert res["bargeins"][0]["client_ms"] < 300
    assert res["stale_packets"] == 0
    assert any(t["kind"] == "interrupt" and t["correct"] for t in res["turns"])
