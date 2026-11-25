"""Vector retrieval: embed the question and query the chunk index."""

from __future__ import annotations

from ..db import ChunkHit, GraphStore
from ..models import Embedder


def vector_search(store: GraphStore, emb: Embedder, question: str, k: int) -> list[ChunkHit]:
    return store.vector_search(emb.embed_query(question), k)
