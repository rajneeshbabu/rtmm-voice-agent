"""VLM interface + prompt/context assembly."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import AsyncIterator, Protocol

_PROMPT = (
    "You are a friendly real-time voice assistant. You can see through a camera that the user "
    "controls; each message comes with the current camera view. "
    "Your words are spoken aloud: reply in one or two short sentences, start with the answer, "
    "and use no lists, markdown or emoji. Never say 'image', 'photo' or 'frame'.\n"
    "Rules:\n"
    "1. Reply to what the user actually said. Use the camera only when the question is about "
    "something visible. Do not describe the scene unless asked.\n"
    "2. If the user makes a comment, thanks you, greets you or chats (for example 'nice', "
    "'good', 'so', 'thank you'), reply naturally in a few words and do not describe anything.\n"
    "3. The user may be behind the camera, not in front of it. Do not assume that a person you "
    "see is the user. Call them 'the person' unless the user says it is them or asks about "
    "themselves (for example 'what am I holding?').\n"
    "4. If the user corrects you, accept the correction briefly and do not repeat the mistake.\n"
    "5. Never repeat an earlier answer word for word.\n"
    "6. The user's words come from speech recognition and may contain small errors: answer what "
    "they most plausibly meant. If the words make no sense at all, say you didn't catch that and "
    "ask them to repeat."
)
_NOTES = " Older camera views are given as short text notes."


# Sent after the image(s), before the user's words. Without it an 8B VLM treats every
# message that carries a picture as "describe this" ("That's nice." -> a scene description).
# It comes after the images, so the prewarmed prefix (system + history + images) still matches.
_FRAME = ("[The camera view above is context. Most messages are not about it; "
          "use it only if the user asks about something visible.]\nUser: ")


def user_text(turn: "TurnInput") -> str:
    """The current turn's text as the VLM sees it (history keeps the raw words)."""
    return _FRAME + turn.text if turn.images and turn.text else turn.text


def system_prompt(notes: bool = True) -> str:
    return _PROMPT + (_NOTES if notes else "")


SYSTEM_PROMPT = system_prompt()


@dataclass
class TurnInput:
    text: str
    images: list = field(default_factory=list)      # vision.buffer.Keyframe (oldest first)
    memory: list = field(default_factory=list)      # [{"t": -3.2, "summary": "..."}]
    history: list = field(default_factory=list)     # [{"role": ..., "content": str}]


class VLM(Protocol):
    name: str

    def stream(self, turn: TurnInput) -> AsyncIterator[str]: ...


def build_messages(turn: TurnInput, detail: str = "low") -> list[dict]:
    msgs: list[dict] = [{"role": "system", "content": system_prompt(bool(turn.memory))}]
    msgs += turn.history
    content: list[dict] = []
    if turn.memory:
        notes = "; ".join(f"{m['t']}s: {m['summary']}" for m in turn.memory)
        content.append({"type": "text", "text": f"(Earlier camera notes: {notes})"})
    for k in turn.images:
        content.append({"type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{k.b64}", "detail": detail}})
    content.append({"type": "text", "text": user_text(turn)})
    msgs.append({"role": "user", "content": content})
    return msgs
