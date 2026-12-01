import pytest
from conftest import make_config

from research_agent.core.config import ModelRef
from research_agent.core.db import ChunkHit
from research_agent.core.models import ModelError
from research_agent.retrieval import search
from research_agent.retrieval.search import Search


def hit(cid, text=None):
    return ChunkHit(cid, text or f"text of {cid}", "p", "Title", "Sec", "method", 1, 1, 0.0)


class Store:
    def __init__(self):
        self.calls = []

    def vector_search(self, vector, k):
        self.calls.append(("vector", k))
        return [hit("a:1:0"), hit("b:1:0")][:k]

    def text_search(self, query, k):
        self.calls.append(("keyword", k))
        return [hit("c:1:0"), hit("b:1:0")][:k]


class Emb:
    def embed_query(self, text):
        return [0.0]


class Reranker:
    id = "fake/reranker"

    def __init__(self):
        self.seen = []

    def scores(self, query, texts):
        self.seen.append((query, texts))
        # Prefer passages whose text mentions "c".
        return [1.0 if "c:" in t else 0.1 for t in texts]


def test_keyword_search_is_fused_with_vector():
    store = Store()
    hits = Search().passages(store, Emb(), "q", 3)
    assert store.calls == [("vector", 3), ("keyword", 3)]
    # b is in both lists, so it ranks first.
    assert [h.id for h in hits] == ["b:1:0", "a:1:0", "c:1:0"]


def test_rank_without_reranker_keeps_order():
    hits = [hit("a:1:0"), hit("b:1:0"), hit("c:1:0")]
    assert [h.id for h in Search().rank("q", hits, 2)] == ["a:1:0", "b:1:0"]


def test_rank_with_reranker_reorders_and_sets_scores():
    rr = Reranker()
    s = Search(reranker=rr, candidates=50)
    hits = [hit("a:1:0"), hit("b:1:0"), hit("c:1:0")]
    out = s.rank("q", hits, 2)
    assert [h.id for h in out] == ["c:1:0", "a:1:0"]
    assert out[0].score == 1.0
    assert rr.seen[0][0] == "q"


def test_reranker_from_config(monkeypatch):
    config = make_config()
    assert Search.from_config(config).reranker is None
    config.models.reranker = ModelRef(
        provider="bedrock", model="cohere.rerank-v3-5:0", params={"region_name": "us-west-2"}
    )
    rr = Search.from_config(config).reranker
    assert rr.id == "bedrock/cohere.rerank-v3-5:0"
    assert (
        rr._bedrock.model_arn == "arn:aws:bedrock:us-west-2::foundation-model/cohere.rerank-v3-5:0"
    )
    with pytest.raises(ModelError, match="use bedrock or fastembed"):
        search.Reranker("openai", "some-model", {})
