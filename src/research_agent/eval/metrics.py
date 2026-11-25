"""Retrieval and summary metrics."""

from __future__ import annotations

import math


def recall_at_k(retrieved: list[str], gold: list[set[str]], k: int) -> float | None:
    """Share of gold evidence items with at least one supporting chunk in the top k."""
    if not gold:
        return None
    top = set(retrieved[:k])
    return sum(1 for ids in gold if ids & top) / len(gold)


def reciprocal_rank(retrieved: list[str], gold: list[set[str]]) -> float | None:
    """1 / rank of the first retrieved chunk that supports any gold item (0 if none)."""
    if not gold:
        return None
    wanted = set().union(*gold)
    for rank, cid in enumerate(retrieved, start=1):
        if cid in wanted:
            return 1.0 / rank
    return 0.0


def mean(values) -> float | None:
    vals = [v for v in values if v is not None]
    return sum(vals) / len(vals) if vals else None


def percentile(values, p: float) -> float | None:
    vals = sorted(v for v in values if v is not None)
    if not vals:
        return None
    # Nearest-rank percentile: simple and exact for small samples.
    rank = max(1, math.ceil(p / 100 * len(vals)))
    return vals[rank - 1]
