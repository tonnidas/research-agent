"""Hybrid retrieval: fuse vector and graph rankings with reciprocal rank fusion."""

from __future__ import annotations

from ..db import ChunkHit

# Standard RRF constant: damps the advantage of the very top ranks.
RRF_K = 60


def rrf(rankings: dict[str, list[ChunkHit]], k: int) -> tuple[list[ChunkHit], dict[str, dict]]:
    """Fuse ranked lists of chunks; score = sum over lists of 1 / (RRF_K + rank).

    Returns the top k chunks and, per chunk, its rank in each list and fused score.
    """
    scores: dict[str, float] = {}
    by_id: dict[str, ChunkHit] = {}
    ranks: dict[str, dict] = {}
    for name, hits in rankings.items():
        for rank, h in enumerate(hits, start=1):
            scores[h.id] = scores.get(h.id, 0.0) + 1.0 / (RRF_K + rank)
            by_id.setdefault(h.id, h)
            ranks.setdefault(h.id, {})[name] = rank
    order = sorted(scores, key=lambda cid: (-scores[cid], cid))[:k]
    fused = []
    for cid in order:
        h = by_id[cid]
        fused.append(ChunkHit(**{**h.__dict__, "score": scores[cid]}))
        ranks[cid]["rrf"] = round(scores[cid], 5)
    return fused, {cid: ranks[cid] for cid in order}
