import pytest
from conftest import FakeLLM

from research_agent import answer
from research_agent.db import ChunkHit
from research_agent.retrieval.graph import Fact, GraphResult, render_facts
from research_agent.retrieval.hybrid import RRF_K, rrf


def hit(cid, score=0.0):
    return ChunkHit(cid, f"text of {cid}", cid.split(":")[0], "Title", "Sec", "method", 1, 1, score)


def test_rrf_rewards_chunks_found_by_both_lists():
    vector = [hit("a:1:0"), hit("b:1:0"), hit("c:1:0")]
    graph = [hit("c:1:0"), hit("d:1:0")]
    fused, ranks = rrf({"vector": vector, "graph": graph}, 3)
    # b and d both sit at rank 2 in one list; the tie breaks by id.
    assert [h.id for h in fused] == ["c:1:0", "a:1:0", "b:1:0"]
    assert ranks["c:1:0"] == {
        "vector": 3,
        "graph": 1,
        "rrf": round(1 / (RRF_K + 3) + 1 / (RRF_K + 1), 5),
    }
    assert fused[0].score == pytest.approx(1 / (RRF_K + 3) + 1 / (RRF_K + 1))


def test_rrf_ties_break_by_id_and_handles_empty_lists():
    fused, _ = rrf({"vector": [hit("b:1:0")], "graph": [hit("a:1:0")]}, 5)
    assert [h.id for h in fused] == ["a:1:0", "b:1:0"]
    assert rrf({"vector": [], "graph": []}, 5) == ([], {})


def test_render_facts_keeps_only_facts_with_included_passages():
    facts = [Fact("X USES Y", ["b:1:0", "z:9:9"]), Fact("X CITES Z", ["z:9:9"]), Fact("row", [])]
    assert render_facts(facts, [hit("a:1:0"), hit("b:1:0")]) == ["X USES Y [2]"]


def test_hybrid_ask_fuses_graph_and_vector(monkeypatch):
    pools = {}

    def fake_graph(store, question, k, agent_llm):
        pools["graph"] = k
        return GraphResult(
            hits=[hit("g:1:0"), hit("s:1:0")],
            facts=[Fact("P EVALUATED_ON Cora", ["g:1:0"])],
            paths=["Paper:P -EVALUATED_ON-> Dataset:Cora"],
        )

    def fake_vector(self, store, emb, question, k):
        pools["vector"] = k
        return [hit("s:1:0"), hit("v:1:0")]

    monkeypatch.setattr(answer, "graph_retrieve", fake_graph)
    monkeypatch.setattr(answer.Search, "passages", fake_vector)

    class Emb:
        id = "fake/embedder"

    llm = FakeLLM("P is evaluated on Cora [2].")
    r = answer.ask(
        "Q?", store=None, emb=Emb(), llm=llm, llm_id="fake/llm", top_k=2, strategy="hybrid"
    )
    assert pools == {"graph": 4, "vector": 4}
    # s:1:0 is in both lists, so it ranks first.
    assert [h.id for h in r.retrieved] == ["s:1:0", "g:1:0"]
    assert r.citations[0].chunk_id == "g:1:0"
    retrieval = r.trace["retrieval"]
    assert retrieval["facts"] == ["P EVALUATED_ON Cora [2]"]
    assert retrieval["fusion"]["s:1:0"]["vector"] == 1
    assert retrieval["fusion"]["s:1:0"]["graph"] == 2
    assert "Graph facts" in llm.calls[0][1][1]


def test_graph_and_lightrag_strategies_share_the_answer_step(monkeypatch):
    def fake_graph(store, question, k, agent_llm):
        return GraphResult(
            hits=[hit("g:1:0")],
            facts=[Fact("P EVALUATED_ON Cora", ["g:1:0"])],
            paths=["Paper:P -EVALUATED_ON-> Dataset:Cora"],
        )

    monkeypatch.setattr(answer, "graph_retrieve", fake_graph)

    class LightRAG:
        def retrieve(self, store, question, top_k):
            return [hit("l:1:0")], {"strategy": "lightrag", "hits": ["l:1:0"]}

    llm = FakeLLM("Shown in [1].")
    common = dict(store=None, emb=None, llm=llm, llm_id="fake/llm", top_k=2)
    graph = answer.ask("Q?", strategy="graph", **common)
    assert graph.graph_paths == ["Paper:P -EVALUATED_ON-> Dataset:Cora"]
    assert graph.trace["retrieval"]["strategy"] == "graph"
    assert graph.citations[0].chunk_id == "g:1:0"
    light = answer.ask("Q?", strategy="lightrag", lightrag=LightRAG(), **common)
    assert light.citations[0].chunk_id == "l:1:0" and "agent" not in light.trace
    assert sorted(light.trace) == ["llm", "retrieval", "seconds"]
    with pytest.raises(ValueError, match="unknown strategy"):
        answer.ask("Q?", strategy="bogus", **common)
