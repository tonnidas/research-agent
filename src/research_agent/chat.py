"""The one chat: its history in data/chat.json, read and appended to by the API."""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from pathlib import Path

from .answer import REFUSED_REPLY, AnswerResult
from .workspace import write_json_atomic


def reply_text(answer: AnswerResult) -> str:
    """What the agent sees as its earlier reply in the conversation."""
    return REFUSED_REPLY if answer.refused else answer.answer


class ChatHistory:
    """Every turn: {"at", "message", "answer"}, where answer is AnswerResult.to_dict().

    Only the API writes it, one turn at a time (its agent lock); writes replace the file
    atomically, so a concurrent read sees the old or the new history, never half."""

    def __init__(self, path: Path):
        self.path = path

    def turns(self) -> list[dict]:
        if not self.path.exists():
            return []
        return json.loads(self.path.read_text()).get("turns", [])

    def pairs(self) -> list[tuple[str, str]]:
        """(message, reply) for each turn, for the agent's context."""
        return [
            (t["message"], reply_text(AnswerResult.from_dict(t["answer"]))) for t in self.turns()
        ]

    def append(self, message: str, answer: AnswerResult) -> dict:
        turn = {
            "at": datetime.now(UTC).isoformat(timespec="seconds"),
            "message": message,
            "answer": answer.to_dict(),
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        write_json_atomic(self.path, {"turns": [*self.turns(), turn]})
        return turn

    def archive(self) -> Path | None:
        """Move the history to data/chat_archive_<UTC time>.json; None if it is empty."""
        if not self.turns():
            return None
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        target, n = self.path.with_name(f"chat_archive_{stamp}.json"), 1
        while target.exists():  # two archives in the same second
            target, n = self.path.with_name(f"chat_archive_{stamp}-{n}.json"), n + 1
        os.replace(self.path, target)
        return target
