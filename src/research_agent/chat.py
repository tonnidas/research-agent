"""Chat sessions: history-aware question rewriting, slash commands, saved transcripts."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from langchain_core.language_models import BaseChatModel
from pydantic import BaseModel, Field

from .answer import AnswerResult
from .db import GraphStore
from .explore import Neighborhood, find_entity, neighborhood

# Turns of history the rewriter sees, and how much of each answer.
REWRITE_TURNS = 3
REWRITE_ANSWER_CHARS = 600

COMMANDS = {
    "/strategy": "/strategy <name>  switch retrieval: vector, graph, hybrid, agent_pipeline",
    "/why": "/why  show the last answer's trace",
    "/sources": "/sources  print the full text of every cited passage",
    "/graph": "/graph [file]  export the graph used by the last answer to HTML",
    "/new": "/new  save this session and start a fresh one",
    "/save": "/save  save the transcript",
    "/exit": "/exit  save and quit",
    "/help": "/help  list commands",
}

REWRITE_PROMPT = """You rewrite a follow-up question from a conversation about research \
papers into a standalone question.

Replace pronouns and vague references ("they", "it", "that method", "those datasets") with \
the names they refer to in the conversation. Keep the question's meaning and wording \
otherwise. If the question is already standalone, return it unchanged. Do not answer it."""


class _Standalone(BaseModel):
    question: str = Field(description="The standalone question.")


@dataclass
class Turn:
    question: str
    standalone: str
    strategy: str
    result: AnswerResult


def rewrite_question(llm: BaseChatModel, history: list[tuple[str, str]], question: str) -> str:
    """The question made standalone using recent (question, answer) pairs.

    An empty answer means the turn was refused. Unchanged when there is no history.
    """
    if not history:
        return question
    lines = []
    for asked, answer in history[-REWRITE_TURNS:]:
        shown = answer[:REWRITE_ANSWER_CHARS] if answer else "(no answer)"
        lines.append(f"User: {asked}\nAssistant: {shown}")
    out = llm.with_structured_output(_Standalone, method="json_schema").invoke(
        [
            ("system", REWRITE_PROMPT),
            ("human", "Conversation:\n" + "\n\n".join(lines) + f"\n\nFollow-up: {question}"),
        ]
    )
    return out.question.strip() or question


@dataclass
class ChatSession:
    ask: Callable[[str, str], AnswerResult]  # (standalone question, strategy) -> result
    rewrite_llm: BaseChatModel
    sessions_dir: Path
    strategy: str = "agent_pipeline"
    turns: list[Turn] = field(default_factory=list)
    started: datetime = field(default_factory=lambda: datetime.now(UTC))

    @property
    def last(self) -> Turn | None:
        return self.turns[-1] if self.turns else None

    def ask_question(self, question: str) -> Turn:
        history = [(t.standalone, "" if t.result.refused else t.result.answer) for t in self.turns]
        standalone = rewrite_question(self.rewrite_llm, history, question)
        result = self.ask(standalone, self.strategy)
        result.trace["rewrite"] = {"original": question, "standalone": standalone}
        turn = Turn(question, standalone, self.strategy, result)
        self.turns.append(turn)
        return turn

    def path(self) -> Path:
        return self.sessions_dir / f"{self.started.strftime('%Y%m%dT%H%M%SZ')}.json"

    def save(self) -> Path | None:
        """Write the transcript; nothing to write for an empty session."""
        if not self.turns:
            return None
        self.sessions_dir.mkdir(parents=True, exist_ok=True)
        data = {
            "started_at": self.started.isoformat(timespec="seconds"),
            "turns": [
                {
                    **t.result.to_dict(),
                    # After the result's fields: its "question" is the standalone one.
                    "question": t.question,
                    "standalone": t.standalone,
                    "strategy": t.strategy,
                }
                for t in self.turns
            ],
        }
        path = self.path()
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2))
        return path

    def new(self) -> Path | None:
        saved = self.save()
        self.turns = []
        self.started = datetime.now(UTC)
        return saved


def parse_command(line: str) -> tuple[str, str] | None:
    """("/name", argument) for a slash command, None for a question."""
    text = line.strip()
    if not text.startswith("/"):
        return None
    name, _, arg = text.partition(" ")
    return name.lower(), arg.strip()


def answer_graph(store: GraphStore, turn: Turn) -> Neighborhood | None:
    """Edges around the answer's matched entities that the answer's passages support."""
    linked = turn.result.trace.get("retrieval", {}).get("linked_entities", [])
    if not linked:
        return None
    used = {h.id for h in turn.result.retrieved}
    catalog = store.entity_catalog()
    merged: Neighborhood | None = None
    for item in linked:
        label, _, name = item.partition(":")
        entity, _ = find_entity([r for r in catalog if r["label"] == label], name)
        if entity is None:
            continue
        nb = neighborhood(store, entity, hops=1)
        edges = [e for e in nb.edges if used & set(e.chunk_ids)]
        if merged is None:
            merged = Neighborhood(nb.center, {nb.center["id"]: nb.center}, [])
        merged.nodes.setdefault(nb.center["id"], nb.center)
        for e in edges:
            merged.nodes.setdefault(e.start, nb.nodes[e.start])
            merged.nodes.setdefault(e.end, nb.nodes[e.end])
            merged.edges.append(e)
    if merged is None or not merged.edges:
        return None
    return merged
