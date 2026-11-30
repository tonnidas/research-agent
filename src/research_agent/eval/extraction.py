"""Extraction quality: precision, recall, and F1 of extracted edges against a gold set."""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from ..core.db import SIGNATURES
from ..ingest.extract import entity_id
from .dataset import DatasetError

PAPER_SOURCE = "paper"


class GoldEdge(BaseModel):
    """One expected relationship for one paper.

    `source` is "paper" for relationships whose subject is the paper itself
    (PROPOSES, EVALUATED_ON, COMPARES_WITH); `aliases` lists other accepted target names.
    """

    model_config = ConfigDict(extra="forbid")
    paper_id: str
    type: str
    source: str = PAPER_SOURCE
    source_aliases: list[str] = Field(default_factory=list)
    target: str
    aliases: list[str] = Field(default_factory=list)

    @field_validator("type")
    @classmethod
    def _known_type(cls, v: str) -> str:
        if v not in SIGNATURES:
            raise ValueError(f"unknown relationship type {v}")
        return v

    def source_ids(self) -> set[str]:
        return {entity_id(n) for n in [self.source, *self.source_aliases]}

    def target_ids(self) -> set[str]:
        return {entity_id(n) for n in [self.target, *self.aliases]}


def load_gold_edges(path: Path) -> list[GoldEdge]:
    edges = []
    for lineno, line in enumerate(path.read_text().splitlines(), start=1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        try:
            edges.append(GoldEdge.model_validate(json.loads(line)))
        except (json.JSONDecodeError, ValidationError) as e:
            raise DatasetError(f"{path}:{lineno}: {e}") from e
    return edges


def _matches(extracted: dict, gold: GoldEdge) -> bool:
    if extracted["paper_id"] != gold.paper_id or extracted["type"] != gold.type:
        return False
    if gold.source != PAPER_SOURCE and entity_id(extracted["source"]) not in gold.source_ids():
        return False
    names = [extracted["target"], *extracted.get("target_aliases", [])]
    return bool({entity_id(n) for n in names} & gold.target_ids())


def _prf(correct_extracted: int, extracted: int, found_gold: int, gold: int) -> dict:
    """Precision counts extracted edges; recall counts gold edges.

    Two extracted aliases of one gold edge are both correct but recover it only once.
    """
    precision = correct_extracted / extracted if extracted else None
    recall = found_gold / gold if gold else None
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision is not None and recall is not None and precision + recall
        else None
    )
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "extracted": extracted,
        "gold": gold,
    }


def score_extraction(gold: list[GoldEdge], extracted: list[dict]) -> dict:
    """Score per relationship type, only for the papers and types the gold set covers.

    Precision assumes the gold set lists every true edge of a covered type for a covered
    paper; an extracted edge outside it counts as a false positive.
    """
    covered = {(g.paper_id, g.type) for g in gold}
    candidates = [e for e in extracted if (e["paper_id"], e["type"]) in covered]
    by_type: dict[str, dict] = {}
    false_positives, false_negatives = [], []
    totals = [0, 0, 0, 0]
    for rtype in sorted({g.type for g in gold}):
        g_edges = [g for g in gold if g.type == rtype]
        e_edges = [e for e in candidates if e["type"] == rtype]
        correct = [e for e in e_edges if any(_matches(e, g) for g in g_edges)]
        found = [g for g in g_edges if any(_matches(e, g) for e in e_edges)]
        false_positives += [e for e in e_edges if e not in correct]
        false_negatives += [g.model_dump() for g in g_edges if g not in found]
        counts = (len(correct), len(e_edges), len(found), len(g_edges))
        by_type[rtype] = _prf(*counts)
        totals = [t + c for t, c in zip(totals, counts, strict=True)]
    return {
        "papers": sorted({g.paper_id for g in gold}),
        "by_type": by_type,
        "overall": _prf(*totals),
        "false_positives": false_positives,
        "false_negatives": false_negatives,
    }


def duplicate_rate(gold: list[GoldEdge], entities: list[dict]) -> dict:
    """Share of gold entities that are split across more than one graph node.

    Gold entities are the targets (and non-paper sources) of gold edges; names listed as
    aliases of one another count as one entity. A graph node belongs to a gold entity when
    its name or one of its aliases matches one of the entity's names.
    """
    groups: list[tuple[str, set[str]]] = []
    for g in gold:
        src_label, dst_label = SIGNATURES[g.type]
        found = [(dst_label, g.target_ids())]
        if g.source != PAPER_SOURCE:
            found.append((src_label, g.source_ids()))
        for label, ids in found:
            for i, (other_label, other) in enumerate(groups):
                if other_label == label and other & ids:
                    groups[i] = (label, other | ids)
                    break
            else:
                groups.append((label, set(ids)))
    node_names = [
        (e["label"], e["id"], {entity_id(n) for n in [e["name"], *(e.get("aliases") or [])]})
        for e in entities
    ]
    present, split = 0, []
    for label, ids in groups:
        nodes = [nid for lbl, nid, names in node_names if lbl == label and names & ids]
        if nodes:
            present += 1
        if len(nodes) > 1:
            split.append({"label": label, "names": sorted(ids), "nodes": sorted(nodes)})
    return {
        "gold_entities": len(groups),
        "present": present,
        "split": len(split),
        "rate": len(split) / present if present else None,
        "examples": split,
    }
