"""OllamaVLM against the protocol-faithful fake server (no Ollama needed)."""
import asyncio
import socket
import time
from types import SimpleNamespace

from aiohttp import web

from agent.llm.base import TurnInput
from agent.llm.ollama import OllamaVLM
from bench import scene as S
from bench.fake_ollama import FakeOllama


def _port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def _kf(t):
    import base64
    return SimpleNamespace(b64=base64.b64encode(S.jpeg(S.Renderer(0).render(t))).decode())


async def _serve(fake):
    runner = web.AppRunner(fake.app())
    await runner.setup()
    port = _port()
    await web.TCPSite(runner, "127.0.0.1", port).start()
    return runner, port


async def _ttft(vlm, turn):
    t0 = time.perf_counter()
    async for _ in vlm.stream(turn):
        return (time.perf_counter() - t0) * 1000


def test_prewarm_turns_cold_prefill_into_warm():
    async def go():
        fake = FakeOllama(cold_ms=300, warm_ms=40)
        runner, port = await _serve(fake)
        vlm = OllamaVLM(f"http://127.0.0.1:{port}")
        img = [_kf(2.0)]
        cold = await _ttft(vlm, TurnInput("what color is the circle", img))
        img2 = [_kf(9.0)]                                  # scene changed: new prefix
        vlm.prewarm(TurnInput("", img2))
        await asyncio.sleep(0.35)                           # user still talking
        warm = await _ttft(vlm, TurnInput("how many objects do you see", img2))
        vlm.prewarm(TurnInput("", img2))                    # identical prefix -> skipped
        await vlm.close()
        await runner.cleanup()
        return cold, warm, fake.log, vlm.stats

    cold, warm, log, stats = asyncio.run(go())
    assert cold > 250 and warm < 120
    assert [e["hit"] for e in log] == [False, False, True]
    assert log[1]["num_predict"] == 1 and log[1]["text"] == ""
    assert stats["prewarm_skipped"] == 1


def test_answer_is_grounded_and_streamed():
    async def go():
        fake = FakeOllama(cold_ms=10, warm_ms=5, tok_per_s=500)
        runner, port = await _serve(fake)
        vlm = OllamaVLM(f"http://127.0.0.1:{port}")
        out = "".join([t async for t in vlm.stream(TurnInput("what color is the circle", [_kf(2.0)]))])
        await vlm.close()
        await runner.cleanup()
        return out

    assert "red" in asyncio.run(go())


def test_prewarm_coalesces_instead_of_cancelling():
    async def go():
        fake = FakeOllama(cold_ms=200, warm_ms=20)
        runner, port = await _serve(fake)
        vlm = OllamaVLM(f"http://127.0.0.1:{port}")
        kfs = [_kf(t) for t in (2.0, 9.0, 16.0, 30.0)]
        for k in kfs:                             # keyframes faster than one encode
            vlm.prewarm(TurnInput("", [k]))
            await asyncio.sleep(0.03)
        await asyncio.sleep(0.6)
        warm = await _ttft(vlm, TurnInput("what color is the circle", [kfs[-1]]))
        await vlm.close()
        await runner.cleanup()
        return warm, fake.log

    warm, log = asyncio.run(go())
    assert len(log) == 3                          # first, then only the newest pending, then the real one
    assert log[-1]["hit"] and warm < 80


def test_model_without_think_flag_is_retried():
    async def go():
        fake = FakeOllama(cold_ms=5, warm_ms=5, tok_per_s=500, reject_think=True)
        runner, port = await _serve(fake)
        vlm = OllamaVLM(f"http://127.0.0.1:{port}")
        out = "".join([t async for t in vlm.stream(TurnInput("how many objects do you see", [_kf(2.0)]))])
        await vlm.close()
        await runner.cleanup()
        return out, vlm.think

    out, think = asyncio.run(go())
    assert "two" in out and think is None


def test_vllm_style_openai_prewarm():
    """Same warming through the OpenAI-compatible client (vLLM / SGLang prefix caching)."""
    from agent.llm.openai_compat import OpenAICompatVLM

    async def go():
        fake = FakeOllama(cold_ms=300, warm_ms=40)
        runner, port = await _serve(fake)
        vlm = OpenAICompatVLM(f"http://127.0.0.1:{port}/v1", "Qwen/Qwen3-VL-8B-Instruct", "none", prewarm=True)
        img = [_kf(9.0)]
        vlm.prewarm(TurnInput("", img))
        await vlm.wait_warm(timeout=2)
        warm = await _ttft(vlm, TurnInput("how many objects do you see", img))
        out = "".join([t async for t in vlm.stream(TurnInput("what color is the circle", img))])
        await vlm.close()
        await runner.cleanup()
        return warm, out, fake.log

    warm, out, log = asyncio.run(go())
    assert warm < 120 and log[1]["hit"] and log[0]["num_predict"] == 1
    assert "red" in out or "yellow" in out
