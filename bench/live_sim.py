"""Live, narrated simulation against a running agent (for demos).

A synthetic user talks to the agent while a synthetic camera scene changes:
shapes appear, change colour, move and disappear. The script speaks scripted
questions with a synthetic voice (real audio through the real VAD, speech
recognition, VLM and TTS), interrupts the agent twice, and prints everything as
it happens: scene changes, what the user said, what the agent heard, its answer,
time to first audio and barge-in stop time. A scorecard follows at the end.

    python -m bench.live_sim                          # agent on ws://localhost:8765/ws
    python -m bench.live_sim --url ws://localhost:PORT/ws
"""
from __future__ import annotations

import argparse
import asyncio
import statistics
import sys
import time
from pathlib import Path

from bench import scene as S
from bench.sim_client import SimClient, now_ms

C = {"dim": "\033[2m", "b": "\033[1m", "user": "\033[38;5;75m", "agent": "\033[38;5;114m",
     "scene": "\033[38;5;179m", "warn": "\033[38;5;203m", "x": "\033[0m"}
if not sys.stdout.isatty():
    C = {k: "" for k in C}


def _scene_lines() -> list[tuple[float, str]]:
    """Human-readable scene changes, grouped by time."""
    names = {}
    by_t: dict[float, list[str]] = {}
    for at, op, a in S.SCENE_EVENTS:
        if op == "add":
            names[a.name] = (a.color, a.shape)
            side = "left" if a.x < 0.4 else "right" if a.x > 0.6 else "centre"
            by_t.setdefault(at, []).append(f"a {a.color} {a.shape} appears ({side})")
        elif op == "color":
            _, shape = names[a[0]]
            by_t.setdefault(at, []).append(f"the {shape} turns {a[1]}")
            names[a[0]] = (a[1], shape)
        elif op == "move":
            by_t.setdefault(at, []).append(f"the {names[a[0]][1]} moves {'left' if a[1] < 0.5 else 'right'}")
        elif op == "remove":
            by_t.setdefault(at, []).append(f"the {names[a][1]} is removed")
    return sorted((t, ", ".join(v)) for t, v in by_t.items())


class LiveSim(SimClient):
    def __init__(self, url: str):
        super().__init__(url)
        self.t0_wall = None
        self._said: set[int] = set()
        self._speaking_turn = None
        self._printed_first: set[int] = set()

    # ------------------------------------------------------------------ output
    def _t(self) -> str:
        t = 0.0 if self.t0_wall is None else (now_ms() - self.t0_wall) / 1000
        return f"{C['dim']}[{t:5.1f}s]{C['x']}"

    def _line(self, text: str) -> None:
        if self._speaking_turn is not None:        # end an agent line that is still streaming
            print()
            self._speaking_turn = None
        print(f"{self._t()} {text}", flush=True)

    def _last_utterance(self, kind: str | None = None, before: float | None = None):
        ms = [m for _, _, m in self.speech if "end_client" in m and (kind is None or m["kind"] == kind)
              and (before is None or m["end_client"] <= before)]
        return max(ms, key=lambda m: m["end_client"]) if ms else None

    # ------------------------------------------------------------------ events from the agent
    def _on_rx(self, msg):
        n_events = len(self.events)
        first = set(self.first_audio)
        super()._on_rx(msg)
        if isinstance(msg, bytes):
            for tid in set(self.first_audio) - first:     # first audio packet of a turn
                u = self._last_utterance(before=self.first_audio[tid])
                if u is not None and tid not in self._printed_first:
                    self._printed_first.add(tid)
                    ms = self.first_audio[tid] - u["end_client"]
                    col = C["agent"] if ms < 500 else C["warn"]
                    self._line(f"   {col}▶ agent starts speaking {ms:.0f} ms after the user stopped{C['x']}")
            return
        if len(self.events) == n_events:
            return
        ev = self.events[-1]
        t = ev["type"]
        if t == "transcript_final" and ev.get("text"):
            self._line(f"   {C['dim']}agent heard:{C['x']} “{ev['text']}”")
        elif t == "assistant_chunk":
            if self._speaking_turn != ev["turn_id"]:
                if self._speaking_turn is not None:
                    print()
                print(f"{self._t()}    {C['agent']}{C['b']}agent:{C['x']}{C['agent']} {ev['text']}{C['x']}",
                      end="", flush=True)
                self._speaking_turn = ev["turn_id"]
            else:
                print(f"{C['agent']} {ev['text']}{C['x']}", end="", flush=True)
        elif t == "interrupt" and ev.get("reason") is None:
            u = max((m for _, _, m in self.speech if m["kind"] == "interrupt" and "start_client" in m),
                    key=lambda m: m["start_client"], default=None)
            ms = "" if u is None else f" {ev['_rx'] - u['start_client']:.0f} ms after the user started talking"
            self._line(f"   {C['warn']}{C['b']}✋ BARGE-IN:{C['x']}{C['warn']} agent audio flushed{ms}{C['x']}")
        elif t == "keyframe" and ev.get("reason") in ("first", "change"):
            s = ev["stats"]
            self._line(f"   {C['scene']}📷 vision: new keyframe ({ev['reason']}) · {s['frames_in']} frames in → "
                       f"{s['keyframes']} keyframes ({100 * s['keyframe_rate']:.1f}% fully processed){C['x']}")
        elif t == "turn_metrics" and self._speaking_turn == ev.get("turn_id"):
            # the agent finished this answer: close its line with the model's first-token time
            vlm = ev["llm_first_token"] - ev["llm_start"] if "llm_first_token" in ev and "llm_start" in ev else None
            print(f"  {C['dim']}(VLM first token {vlm:.0f} ms){C['x']}" if vlm is not None else "", flush=True)
            self._speaking_turn = None

    # ------------------------------------------------------------------ narration of the script
    async def _narrate(self):
        scene = _scene_lines()
        si = 0
        while True:
            await asyncio.sleep(0.02)
            if self.t0_wall is None:
                continue
            el = (now_ms() - self.t0_wall) / 1000
            while si < len(scene) and scene[si][0] <= el:
                self._line(f"{C['scene']}🎬 scene: {scene[si][1]}{C['x']}")
                si += 1
            for _, _, m in self.speech:
                key = (m["kind"], m["start_sample"])
                if "start_client" in m and hash(key) not in self._said:
                    self._said.add(hash(key))
                    tag = "user interrupts" if m["kind"] == "interrupt" else "user says"
                    self._line(f"{C['user']}{C['b']}🗣  {tag}:{C['x']}{C['user']} “{m['text']}”{C['x']}")

    async def run(self) -> dict:
        nar = asyncio.create_task(self._narrate())
        try:
            return await super().run()
        finally:
            nar.cancel()


def scorecard(res: dict) -> None:
    q = [t for t in res["turns"] if t["kind"] == "question"]
    ttfab = [t["ttfab_client_ms"] for t in res["turns"] if t.get("ttfab_client_ms") is not None]
    barge = [b["client_ms"] for b in res["bargeins"] if b.get("client_ms") is not None]
    ok = sum(t["correct"] for t in res["turns"])
    v = res.get("vision", {})
    print(f"\n{C['b']}══════════════ SCORECARD ══════════════{C['x']}")
    print(f"answers with the facts true at question time : {ok} / {len(res['turns'])}"
          f"  ({len(q)} questions + {len(res['turns']) - len(q)} interruptions)")
    if ttfab:
        under = sum(x < 500 for x in ttfab)
        print(f"time to first audio (client)                 : median {statistics.median(ttfab):.0f} ms, "
              f"{under}/{len(ttfab)} turns under 500 ms")
    if barge:
        print(f"barge-in: speech onset → playback flushed    : {', '.join(f'{x:.0f}' for x in barge)} ms "
              f"(target < 150 ms)")
    print(f"stale audio packets after an interruption    : {res['stale_packets']}")
    if v:
        print(f"video frames → keyframes fully processed     : {v.get('frames_in')} → {v.get('keyframes')} "
              f"({100 * v.get('keyframe_rate', 0):.1f}%)")
    print(f"{C['b']}═══════════════════════════════════════{C['x']}")


def _default_url() -> str:
    """The agent's own port: run.sh writes it to .agent-port (8765 is not always free)."""
    f = Path(__file__).resolve().parent.parent / ".agent-port"
    port = f.read_text().strip() if f.exists() else "8765"
    return f"ws://localhost:{port}/ws"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=_default_url())
    a = ap.parse_args()
    print(f"{C['b']}Live simulation: a synthetic user and camera talking to the real agent{C['x']}")
    print(f"{C['dim']}{len(S.TURNS)} spoken questions, 2 interruptions, {len(_scene_lines())} scene changes, "
          f"{S.DURATION:.0f} s. Agent: {a.url}{C['x']}\n")
    t0 = time.perf_counter()
    res = asyncio.run(LiveSim(a.url).run())
    scorecard(res)
    print(f"{C['dim']}finished in {time.perf_counter() - t0:.0f} s{C['x']}")


if __name__ == "__main__":
    main()
