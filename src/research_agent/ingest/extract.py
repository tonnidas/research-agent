"""Schema-constrained LLM extraction of entities and relationships from chunks."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import asdict, dataclass, field
from typing import Literal

from langchain_core.exceptions import OutputParserException
from langchain_core.language_models import BaseChatModel
from pydantic import BaseModel, Field, ValidationError

# Bump when the prompt or validation changes, so chunks are re-extracted.
EXTRACT_VERSION = 1

PAPER = "Paper"
ENTITY_TYPES = ("Method", "Dataset", "Problem", "Concept")
# Relationship type -> (source label, target label).
SIGNATURES: dict[str, tuple[str, str]] = {
    "PROPOSES": (PAPER, "Method"),
    "EVALUATED_ON": (PAPER, "Dataset"),
    "COMPARES_WITH": (PAPER, "Method"),
    "ADDRESSES": ("Method", "Problem"),
    "EXTENDS": ("Method", "Method"),
    "USES": ("Method", "Concept"),
}
THIS_PAPER = "THIS_PAPER"
# Paper-side aliases the model sometimes uses instead of THIS_PAPER.
_PAPER_ALIASES = {"this paper", "the paper", "this work", "we", "our work", "the authors"}
MAX_NAME_WORDS = 8

SYSTEM_PROMPT = f"""You extract a knowledge graph from one passage of a machine learning paper.

Entity types (use the exact name written in the passage, short, no descriptions):
- Method: a named method, model, algorithm, or framework, e.g. GRACE, GCN, DeepWalk, GraphSAGE.
- Dataset: a named dataset, e.g. Cora, PubMed, PPI, ogbn-arxiv.
- Problem: a named research problem or limitation, e.g. false negatives, over-smoothing.
- Concept: a named technique or idea, e.g. contrastive learning, message passing, edge dropping.
Skip generic phrases such as "our method", "real-world datasets", "existing methods", "baselines".

Relations (source -> target):
- PROPOSES: {THIS_PAPER} -> Method the paper introduces.
- EVALUATED_ON: {THIS_PAPER} -> Dataset the paper runs experiments on.
- COMPARES_WITH: {THIS_PAPER} -> Method used as a baseline in its experiments.
- ADDRESSES: Method -> Problem it is designed to solve.
- EXTENDS: Method -> Method it builds on.
- USES: Method -> Concept it relies on.
Only include facts stated in this passage. If nothing qualifies, return empty lists."""


class _Entity(BaseModel):
    name: str
    type: Literal["Method", "Dataset", "Problem", "Concept"]


class _Relation(BaseModel):
    type: Literal["PROPOSES", "EVALUATED_ON", "ADDRESSES", "EXTENDS", "COMPARES_WITH", "USES"]
    source: str
    target: str


class _Extraction(BaseModel):
    entities: list[_Entity] = Field(default_factory=list)
    relations: list[_Relation] = Field(default_factory=list)


@dataclass
class Entity:
    label: str
    id: str
    name: str


@dataclass
class Relation:
    type: str
    source: Entity  # label "Paper" for paper-side relations
    target: Entity


@dataclass
class ChunkExtraction:
    chunk_id: str
    entities: list[Entity] = field(default_factory=list)
    relations: list[Relation] = field(default_factory=list)
    dropped: dict[str, int] = field(default_factory=dict)
    # True when the model's output could not be parsed; such results are not cached.
    skipped: bool = False

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> ChunkExtraction:
        rels = [
            Relation(r["type"], Entity(**r["source"]), Entity(**r["target"]))
            for r in d["relations"]
        ]
        return cls(
            d["chunk_id"],
            [Entity(**e) for e in d["entities"]],
            rels,
            d["dropped"],
            d.get("skipped", False),
        )


def _norm(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower()
    return re.sub(r"\s+", " ", text).strip()


def entity_id(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", _norm(name)).strip("-")


def validate(raw: _Extraction, chunk_text: str, paper_id: str, paper_title: str) -> ChunkExtraction:
    """Keep only grounded, well-typed items; count what was dropped and why."""
    text = f" {_norm(chunk_text)} "
    dropped: dict[str, int] = {}

    def drop(reason: str) -> None:
        dropped[reason] = dropped.get(reason, 0) + 1

    def grounded(name: str) -> bool:
        n = _norm(name)
        return bool(n) and len(n.split()) <= MAX_NAME_WORDS and n in text

    entities: dict[tuple[str, str], Entity] = {}
    by_name: dict[str, Entity] = {}
    for e in raw.entities:
        if not grounded(e.name):
            drop("entity_not_in_text")
            continue
        ent = Entity(e.type, entity_id(e.name), e.name.strip())
        entities.setdefault((ent.label, ent.id), ent)
        by_name.setdefault(_norm(e.name), ent)

    paper = Entity(PAPER, paper_id, paper_title)

    def endpoint(name: str, label: str) -> tuple[Entity | None, bool]:
        """The endpoint entity, and whether it is new (named only in the relation)."""
        n = _norm(name)
        if label == PAPER:
            is_paper = name.strip() == THIS_PAPER or n in _PAPER_ALIASES or n == _norm(paper_title)
            return (paper if is_paper else None), False
        known = by_name.get(n)
        if known is not None:
            return (known if known.label == label else None), False
        # The model may name an endpoint without listing it as an entity.
        if grounded(name):
            return Entity(label, entity_id(name), name.strip()), True
        return None, False

    relations: dict[tuple, Relation] = {}
    for r in raw.relations:
        src_label, dst_label = SIGNATURES[r.type]
        (source, src_new), (target, dst_new) = (
            endpoint(r.source, src_label),
            endpoint(r.target, dst_label),
        )
        if source is None or target is None:
            drop("relation_endpoint_invalid")
            continue
        if (source.label, source.id) == (target.label, target.id):
            drop("relation_self_loop")
            continue
        for ent, new in ((source, src_new), (target, dst_new)):
            if new:
                entities.setdefault((ent.label, ent.id), ent)
                by_name.setdefault(_norm(ent.name), ent)
        key = (r.type, source.label, source.id, target.label, target.id)
        relations.setdefault(key, Relation(r.type, source, target))
    return ChunkExtraction("", list(entities.values()), list(relations.values()), dropped)


def extract_chunk(
    llm: BaseChatModel, chunk: dict, paper_id: str, paper_title: str
) -> ChunkExtraction:
    structured = llm.with_structured_output(_Extraction, method="json_schema")
    messages = [
        ("system", SYSTEM_PROMPT),
        (
            "human",
            f"Paper title: {paper_title}\nSection: {chunk['section_title']}\n\n"
            f"Passage:\n{chunk['text']}",
        ),
    ]
    raw = None
    for _ in range(2):  # one retry for malformed output; other errors propagate
        try:
            raw = structured.invoke(messages)
            break
        except (OutputParserException, ValidationError):
            continue
    if raw is None:
        return ChunkExtraction(chunk["id"], dropped={"invalid_output": 1}, skipped=True)
    result = validate(raw, chunk["text"], paper_id, paper_title)
    result.chunk_id = chunk["id"]
    return result
