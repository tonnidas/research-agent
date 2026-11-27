"""Chat CLI slash commands. The chat agent itself is agent_tools."""

from __future__ import annotations

COMMANDS = {
    "/why": "/why  show the last answer's trace (tool calls, tokens)",
    "/sources": "/sources  print the full text of every cited passage",
    "/new": "/new  save this session and start a fresh one",
    "/save": "/save  save the transcript",
    "/exit": "/exit  save and quit",
    "/help": "/help  list commands",
}


def parse_command(line: str) -> tuple[str, str] | None:
    """("/name", argument) for a slash command, None for a question."""
    text = line.strip()
    if not text.startswith("/"):
        return None
    name, _, arg = text.partition(" ")
    return name.lower(), arg.strip()
