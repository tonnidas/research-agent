"""Benchmark questions and resolution of gold evidence to chunk IDs."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, ValidationError, model_validator

QuestionType = Literal["lookup", "multi_hop", "aggregation", "comparison", "unanswerable"]


class GoldEvidence(BaseModel):
    """A short quote from one paper that supports the reference answer.

    Quotes instead of chunk IDs keep the benchmark valid when chunking changes.
    """

    model_config = ConfigDict(extra="forbid")
    paper_id: str
    quote: str


class Question(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    type: QuestionType
    question: str
    answer: str = ""
    answerable: bool = True
    gold_evidence: list[GoldEvidence] = []

    @model_validator(mode="after")
    def _consistent(self) -> Question:
        if self.answerable and (not self.answer or not self.gold_evidence):
            raise ValueError("answerable questions need an answer and gold_evidence")
        if self.type == "unanswerable" and self.answerable:
            raise ValueError("type 'unanswerable' requires answerable: false")
        return self


class DatasetError(Exception):
    pass


def load_questions(path: Path) -> list[Question]:
    if not path.exists():
        raise DatasetError(f"{path} does not exist")
    questions, seen = [], set()
    for lineno, line in enumerate(path.read_text().splitlines(), start=1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        try:
            q = Question.model_validate(json.loads(line))
        except (json.JSONDecodeError, ValidationError) as e:
            raise DatasetError(f"{path}:{lineno}: {e}") from e
        if q.id in seen:
            raise DatasetError(f"{path}:{lineno}: duplicate id {q.id}")
        seen.add(q.id)
        questions.append(q)
    if not questions:
        raise DatasetError(f"{path} has no questions")
    return questions


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def resolve_gold(
    question: Question, chunks_by_paper: dict[str, list[dict]]
) -> tuple[list[set[str]], list[GoldEvidence]]:
    """Map each gold quote to the chunk IDs that contain it.

    Returns one set per resolved quote, plus the quotes that matched no chunk.
    """
    resolved, missing = [], []
    for ev in question.gold_evidence:
        quote = _norm(ev.quote)
        ids = {c["id"] for c in chunks_by_paper.get(ev.paper_id, []) if quote in _norm(c["text"])}
        if ids:
            resolved.append(ids)
        else:
            missing.append(ev)
    return resolved, missing
