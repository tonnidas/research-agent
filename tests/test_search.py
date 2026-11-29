import pytest

from research_agent.config import Config, RerankerRef
from research_agent.db import ChunkHit
from research_agent.models import ModelError
from research_agent.retrieval import search
from research_agent.retrieval.search import Search, make_reranker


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
    hits = Search(keyword=True).passages(store, Emb(), "q", 3)
    assert store.calls == [("vector", 3), ("keyword", 3)]
    # b is in both lists, so it ranks first.
    assert [h.id for h in hits] == ["b:1:0", "a:1:0", "c:1:0"]


def test_keyword_off_uses_vector_only():
    store = Store()
    hits = Search(keyword=False).passages(store, Emb(), "q", 3)
    assert store.calls == [("vector", 3)]
    assert [h.id for h in hits] == ["a:1:0", "b:1:0"]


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


def test_pool_is_candidates_only_with_a_reranker():
    assert Search().pool(8) == 8
    assert Search(reranker=Reranker(), candidates=50).pool(8) == 50


def test_reranker_from_config(monkeypatch):
    config = Config()
    assert make_reranker(config) is None
    config.retrieval.reranker = RerankerRef(
        provider="bedrock", model="cohere.rerank-v3-5:0", region="us-west-2"
    )
    rr = make_reranker(config)
    assert rr.id == "bedrock/cohere.rerank-v3-5:0"
    assert rr._arn == "arn:aws:bedrock:us-west-2::foundation-model/cohere.rerank-v3-5:0"
    with pytest.raises(ModelError, match="only bedrock"):
        search.Reranker("openai", "some-model", "us-west-2", None)
