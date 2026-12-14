import asyncio
import time
from types import SimpleNamespace

import numpy as np
import pytest

from agent.audio.vad import Endpointer, looks_complete
from agent.config import Config
from agent.events import EventBus
from agent.llm.base import TurnInput
from agent.llm.mock import answer
from agent.pipeline.turn import TurnRunner
from agent.protocol import AUDIO_IN, AUDIO_OUT, VIDEO_IN, pack, unpack
from agent.tts.chunker import Chunker
from agent.tts.engines import MockTTS
from agent.vision.buffer import VisualBuffer
from bench import scene as S


# ---------------------------------------------------------------- protocol
def test_protocol_roundtrip():
    for kind in (AUDIO_IN, VIDEO_IN):
        p = unpack(pack(kind, 7, 123.5, b"abc"))
        assert (p.kind, p.seq, p.ts_ms, p.payload) == (kind, 7, 123.5, b"abc")
    p = unpack(pack(AUDIO_OUT, 1, 2.0, b"\x01\x02", turn_id=42))
    assert p.turn_id == 42 and p.payload == b"\x01\x02"


def test_protocol_rejects_garbage():
    with pytest.raises(ValueError):
        unpack(b"\x01\x00")
    with pytest.raises(ValueError):
        unpack(pack(9, 0, 0.0, b""))


# ---------------------------------------------------------------- chunker
def _chunks(text, **kw):
    c, out = Chunker(**kw), []
    for tok in text.split(" "):
        out += c.push(tok + " ")
    last = c.flush()
    return out + ([last] if last else [])


def test_chunker_first_chunk_is_short_and_text_preserved():
    text = "The circle is red, on the left side. It is next to a blue square and a green triangle."
    ch = _chunks(text, first_min=2, first_max=4)
    assert ch[0] == "The circle is red,"
    assert " ".join(ch) == text
    assert all(len(c.split()) <= 18 for c in ch)


def test_chunker_caps_first_chunk_without_punctuation():
    ch = _chunks("I can see three objects a red circle and a blue square", first_max=4)
    assert len(ch[0].split()) == 4


# ---------------------------------------------------------------- endpointer
def _run(ep, probs, text=""):
    evs = []
    for i, p in enumerate(probs):
        evs += [(e.kind, i) for e in ep.step(p, i * 32.0, text)]
    return evs


def test_onset_needs_consecutive_windows():
    ep = Endpointer(onset_windows=2)
    assert _run(ep, [0.9, 0.1, 0.9, 0.1]) == []
    ep = Endpointer(onset_windows=2)
    assert _run(ep, [0.9, 0.9])[0][0] == "onset"


def test_fast_vs_slow_endpoint():
    probs = [0.9] * 15 + [0.0] * 20
    fast = _run(Endpointer(fast_ms=160, slow_ms=480, speculative_ms=32), probs, "what color is the circle")
    slow = _run(Endpointer(fast_ms=160, slow_ms=480, speculative_ms=32), probs, "what color is the")
    t_fast = next(i for k, i in fast if k == "eou")
    t_slow = next(i for k, i in slow if k == "eou")
    assert t_slow - t_fast == (480 - 160) // 32
    assert ("speculative", 15) in fast


def test_speculative_then_resume():
    probs = [0.9] * 10 + [0.0] * 3 + [0.9] * 5 + [0.0] * 20
    ev = [k for k, _ in _run(Endpointer(speculative_ms=32, fast_ms=160), probs, "hello there friend")]
    assert ev[:3] == ["onset", "speculative", "resume"] and ev.count("eou") == 1


def test_short_blip_discarded():
    ev = [k for k, _ in _run(Endpointer(min_utterance_ms=200, fast_ms=160), [0.9] * 3 + [0.0] * 10, "a b c")]
    assert "discard" in ev and "eou" not in ev


def test_looks_complete():
    assert looks_complete("what color is the circle")
    assert not looks_complete("what color is the")
    assert not looks_complete("hi")
    assert looks_complete("what changed")
    assert looks_complete("how many triangles are there")


# ---------------------------------------------------------------- visual buffer
def test_visual_gate_ignores_noise_and_catches_changes():
    cfg = Config()
    vb = VisualBuffer(cfg)
    r = S.Renderer(seed=3)
    keys = []
    for i in range(int(12 * S.FPS)):          # 12 s: events at 8.0 s (triangle added)
        t = i / S.FPS
        kf = vb.ingest(S.jpeg(r.render(t)), t * 1000)
        if kf:
            keys.append((t, kf.reason))
    reasons = [k for _, k in keys]
    assert reasons[0] == "first"
    changes = [t for t, k in keys if k == "change"]
    assert len(changes) == 1 and 8.0 <= changes[0] <= 8.3
    assert len(keys) <= 5                     # first + ~2 heartbeats + 1 change
    sel = vb.select_for_turn()
    assert "triangle" in sel["images"][-1].facts["summary"]


def test_refresh_promotes_change_inside_debounce():
    cfg = Config(min_keyframe_gap_ms=10_000, heartbeat_keyframe_ms=10_000)
    vb = VisualBuffer(cfg)
    r = S.Renderer(seed=1)
    vb.ingest(S.jpeg(r.render(7.5)), 7500)
    vb.ingest(S.jpeg(r.render(8.2)), 8200)    # change, but debounced
    assert len(vb.ring) == 1
    assert vb.refresh_for_query() is not None
    assert "triangle" in vb.select_for_turn()["images"][-1].facts["summary"]


# ---------------------------------------------------------------- grounded mock VLM
def _turn(objs, text):
    kf = SimpleNamespace(facts={"objects": objs, "summary": "x"})
    return TurnInput(text, [kf])


def test_mock_vlm_grounding_and_followup():
    objs = [{"color": "red", "shape": "circle", "position": "left"},
            {"color": "blue", "shape": "square", "position": "right"}]
    i, a = answer("what color is the circle", _turn(objs, ""), None)
    assert "red" in a
    _, a2 = answer("and the square", _turn(objs, ""), i)
    assert "blue" in a2
    _, a3 = answer("how many objects do you see", _turn(objs, ""), None)
    assert "two" in a3


# ---------------------------------------------------------------- cancellation
class FakeOut:
    def __init__(self):
        self.sent = []

    async def send_bytes(self, b):
        self.sent.append((time.perf_counter(), b))

    async def send_json(self, o):
        pass


class SlowLLM:
    name = "slow"

    async def stream(self, turn):
        for w in ("The circle is red, on the left side. " * 20).split(" "):
            await asyncio.sleep(0.01)
            yield w + " "


def test_cancel_stops_generation_and_audio_quickly():
    async def go():
        from concurrent.futures import ThreadPoolExecutor
        out = FakeOut()
        cfg = Config()
        r = TurnRunner(1, TurnInput("q"), SlowLLM(), MockTTS(), ThreadPoolExecutor(1), out,
                       EventBus(), cfg, {}).start()
        r.release()
        while not out.sent:
            await asyncio.sleep(0.005)
        await asyncio.sleep(0.2)
        t0 = time.perf_counter()
        r.cancel()
        cancel_ms = (time.perf_counter() - t0) * 1000
        n = len(out.sent)
        await asyncio.sleep(0.3)
        assert len(out.sent) == n               # nothing sent after cancel
        assert all(t.done() for t in r._tasks)
        assert cancel_ms < 5
        assert r.heard_text().startswith("The circle")

    asyncio.run(go())


def test_gate_holds_audio_until_release():
    async def go():
        from concurrent.futures import ThreadPoolExecutor
        out = FakeOut()
        r = TurnRunner(1, TurnInput("q"), SlowLLM(), MockTTS(), ThreadPoolExecutor(1), out,
                       EventBus(), Config(), {}).start()
        await asyncio.sleep(0.3)
        assert out.sent == [] and "first_tts_done" in r.trace   # prefetched, not played
        r.release()
        await asyncio.sleep(0.05)
        assert out.sent
        r.cancel()

    asyncio.run(go())


# ---------------------------------------------------------------- hybrid ASR (Whisper final)
def test_looks_complete_ignores_whisper_punctuation():
    from agent.audio.vad import looks_complete
    assert looks_complete("What am I holding?")
    assert not looks_complete("What colour is the.")


def test_hybrid_asr_uses_whisper_text_and_drops_hallucinations():
    import threading
    from types import SimpleNamespace
    from agent.audio.asr import MockASR
    from agent.audio.whisper_asr import HybridASR

    class FakeWhisper:
        def __init__(self, text, nsp=0.0, lp=-0.2):
            self.text, self.nsp, self.lp, self.calls = text, nsp, lp, []

        def transcribe(self, x, **kw):
            self.calls.append(len(x))
            return iter([SimpleNamespace(text=" " + self.text, no_speech_prob=self.nsp,
                                         avg_logprob=self.lp)]), None

    w = FakeWhisper("What am I holding?")
    a = HybridASR(MockASR(["earl boy gigago"]), (w, threading.Lock()))
    a.accept(np.zeros(512, np.float32))
    a.accept(np.zeros(512, np.float32))
    assert a.partial() == "earl boy gigago"          # live captions stay streaming
    assert a.finalize() == "What am I holding?"      # the VLM gets Whisper's text
    assert w.calls == [1024]
    a.rebuild(np.zeros(2048, np.float32))
    a.finalize()
    assert w.calls[-1] == 2048                        # rebuild replaces the buffered audio
    a.reset()
    assert a.finalize() == ""

    t = HybridASR(MockASR(), (FakeWhisper("Thank you."), threading.Lock()))
    t.accept(np.zeros(512, np.float32))
    assert t.finalize() == ""                         # classic Whisper hallucination on noise
    h = HybridASR(MockASR(), (FakeWhisper("blah", nsp=0.9, lp=-1.5), threading.Lock()))
    h.accept(np.zeros(512, np.float32))
    assert h.finalize() == ""                         # Whisper says: not speech


def test_framing_keeps_prewarm_prefix_and_raw_history():
    from types import SimpleNamespace
    from agent.llm.base import TurnInput, build_messages
    img = [SimpleNamespace(b64="AAAA")]
    hist = [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "Hi!"}]
    warm = build_messages(TurnInput("", img, [], hist))
    real = build_messages(TurnInput("That's nice.", img, [], hist))
    assert warm[:-1] == real[:-1]                                   # system + history identical
    assert warm[-1]["content"][:-1] == real[-1]["content"][:-1]     # image part identical
    assert real[-1]["content"][-1]["text"].endswith("User: That's nice.")
    assert real[1]["content"] == "hello"                            # history stays raw
    assert build_messages(TurnInput("hi", [], [], []))[-1]["content"][-1]["text"] == "hi"  # no image, no note
