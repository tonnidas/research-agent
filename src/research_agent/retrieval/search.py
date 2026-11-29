"""Passage search shared by every strategy: vector plus keyword, then optional reranking."""

from __future__ import annotations

from dataclasses import dataclass, replace

from ..config import Config
from ..db import ChunkHit, GraphStore
from ..models import Embedder, ModelError
from .hybrid import rrf


class Reranker:
    """Scores passages against a query. Only Bedrock (Cohere Rerank) is supported: chat
    providers such as OpenAI, Anthropic, Groq, and Ollama have no rerank API."""

    def __init__(self, provider: str, model: str, region: str | None, profile: str | None):
        if provider != "bedrock":
            raise ModelError(f"unsupported reranker provider {provider!r}; only bedrock")
        import boto3

        session = boto3.Session(profile_name=profile, region_name=region)
        self._client = session.client("bedrock-agent-runtime")
        region = session.region_name
        if not region:
            raise ModelError("the Bedrock reranker needs a region: set retrieval.reranker.region")
        self._arn = f"arn:aws:bedrock:{region}::foundation-model/{model}"
        self.id = f"bedrock/{model}"

    def scores(self, query: str, texts: list[str]) -> list[float]:
        resp = self._client.rerank(
            queries=[{"type": "TEXT", "textQuery": {"text": query}}],
            sources=[
                {
                    "type": "INLINE",
                    "inlineDocumentSource": {"type": "TEXT", "textDocument": {"text": t}},
                }
                for t in texts
            ],
            rerankingConfiguration={
                "type": "BEDROCK_RERANKING_MODEL",
                "bedrockRerankingConfiguration": {
                    "numberOfResults": len(texts),
                    "modelConfiguration": {"modelArn": self._arn},
                },
            },
        )
        out = [0.0] * len(texts)
        for r in resp["results"]:
            out[r["index"]] = r["relevanceScore"]
        return out


def make_reranker(config: Config) -> Reranker | None:
    ref = config.retrieval.reranker
    if ref is None:
        return None
    return Reranker(ref.provider, ref.model, ref.region, ref.profile)


@dataclass
class Search:
    """How passages are found and ordered; built once from config."""

    keyword: bool = True
    reranker: Reranker | None = None
    candidates: int = 50

    @classmethod
    def from_config(cls, config: Config) -> Search:
        r = config.retrieval
        return cls(r.keyword, make_reranker(config), r.candidates)

    def pool(self, top_k: int) -> int:
        """Passages to gather per list before the final cut."""
        return self.candidates if self.reranker else top_k

    def passages(self, store: GraphStore, emb: Embedder, query: str, k: int) -> list[ChunkHit]:
        """Top k passages by vector search, merged with keyword search when enabled."""
        vector = store.vector_search(emb.embed_query(query), k)
        if not self.keyword:
            return vector
        fused, _ = rrf({"vector": vector, "keyword": store.text_search(query, k)}, k)
        return fused

    def rank(self, query: str, hits: list[ChunkHit], top_k: int) -> list[ChunkHit]:
        """The top_k hits, reordered by the reranker when there is one."""
        if self.reranker is None or len(hits) <= 1:
            return hits[:top_k]
        scores = self.reranker.scores(query, [h.text for h in hits])
        order = sorted(range(len(hits)), key=lambda i: -scores[i])[:top_k]
        return [replace(hits[i], score=scores[i]) for i in order]

    def describe(self) -> dict:
        return {
            "keyword": self.keyword,
            "reranker": self.reranker.id if self.reranker else None,
            "candidates": self.candidates if self.reranker else None,
        }
