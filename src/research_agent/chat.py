"""The one shared chat: its history in data/chat.json, and the CLI's slash commands.

The CLI and the web UI read and append to the same file, so both show one conversation.
"""

from __future__ import annotations

import fcntl
import json
import os
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

from .answer import REFUSED_REPLY, AnswerResult

COMMANDS = {
    "/why": "/why  show the last answer's trace (tool calls, tokens)",
    "/sources": "/sources  print the full text of every cited passage",
    "/archive": "/archive  move the chat history to an archive file and start empty",
    "/exit": "/exit  quit (the history is already saved)",
    "/help": "/help  list commands",
}


def parse_command(line: str) -> tuple[str, str] | None:
    """("/name", argument) for a slash command, None for a question."""
    text = line.strip()
    if not text.startswith("/"):
        return None
    name, _, arg = text.partition(" ")
    return name.lower(), arg.strip()


def reply_text(answer: AnswerResult) -> str:
    """What the agent sees as its earlier reply in the conversation."""
    return REFUSED_REPLY if answer.refused else answer.answer


class ChatHistory:
    """Every turn: {"at", "message", "answer"}, where answer is AnswerResult.to_dict().

    A lock file serializes writers, since the CLI and the API may run at the same time."""

    def __init__(self, path: Path):
        self.path = path
        self.lock_path = path.with_name(f".{path.name}.lock")

    @contextmanager
    def _locked(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.lock_path.open("w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)

    def _read(self) -> list[dict]:
        if not self.path.exists():
            return []
        return json.loads(self.path.read_text()).get("turns", [])

    def turns(self) -> list[dict]:
        with self._locked():
            return self._read()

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
        with self._locked():
            turns = [*self._read(), turn]
            tmp = self.path.with_name(f".{self.path.name}.tmp")
            tmp.write_text(json.dumps({"turns": turns}, ensure_ascii=False, indent=2))
            os.replace(tmp, self.path)
        return turn

    def archive(self) -> Path | None:
        """Move the history to data/chat_archive_<UTC time>.json; None if it is empty."""
        with self._locked():
            if not self._read():
                return None
            stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
            target, n = self.path.with_name(f"chat_archive_{stamp}.json"), 1
            while target.exists():  # two archives in the same second
                target, n = self.path.with_name(f"chat_archive_{stamp}-{n}.json"), n + 1
            os.replace(self.path, target)
            return target
