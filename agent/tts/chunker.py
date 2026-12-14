"""Incremental text chunker for streaming TTS.

The first chunk is cut aggressively (first clause, or 2-6 words) so audio starts
as early as possible; later chunks follow sentence / clause boundaries so prosody
stays natural. Synthesis of chunk n+1 overlaps playback of chunk n.
"""
from __future__ import annotations

import re

_SENT = re.compile(r"[.!?;:]\s*$")
_CLAUSE = re.compile(r"[,—-]\s*$")


class Chunker:
    def __init__(self, first_min=2, first_max=6, max_words=18, clause_min=8):
        self.first_min, self.first_max = first_min, first_max
        self.max_words, self.clause_min = max_words, clause_min
        self.buf = ""
        self.first = True

    def _words(self) -> int:
        return len(self.buf.split())

    def push(self, token: str) -> list[str]:
        self.buf += token
        out = []
        while True:
            c = self._cut()
            if not c:
                break
            out.append(c)
        return out

    def _cut(self) -> str | None:
        words = self.buf.split()
        if not words:
            return None
        n = len(words)
        complete = self.buf.endswith((" ", "\n"))  # last word finished
        # find earliest boundary that satisfies the rules
        acc = 0
        for m in re.finditer(r"\S+\s+", self.buf):
            acc += 1
            seg = self.buf[: m.end()]
            w = m.group().rstrip()
            if self.first:
                if (acc >= self.first_min and re.search(r"[,.!?;:]$", w)) or acc >= self.first_max:
                    return self._emit(m.end())
            else:
                if re.search(r"[.!?;:]$", w) or (acc >= self.clause_min and w.endswith(",")) \
                        or acc >= self.max_words:
                    return self._emit(m.end())
        return None

    def _emit(self, end: int) -> str:
        chunk, self.buf = self.buf[:end].strip(), self.buf[end:]
        self.first = False
        return chunk

    def flush(self) -> str | None:
        c = self.buf.strip()
        self.buf = ""
        return c or None
