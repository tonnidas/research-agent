import pytest
from conftest import FakeLLM, FakeMessage

from research_agent.answer import ask
from research_agent.db import ChunkHit
from research_agent.retrieval import agent_pipeline as agent
from research_agent.retrieval.agent_pipeline import MAX_REPLANS
from research_agent.retrieval.graph import Fact, GraphResult, Linked


def hit(cid):
    return ChunkHit(cid, f"text of {cid}", cid.split(":")[0], "Title", "Sec", "method", 1, 1, 0.0)


class ScriptedAgent:
    """Agent model fake: returns queued structured outputs per schema name."""

    def __init__(self, **queues):
        self.queues = {k: list(v) for k, v in queues.items()}
        self.calls: list[str] = []

    def with_structured_output(self, schema, method=None, include_raw=False):
        fake = self

        class Bound:
            def invoke(self, messages):
                fake.calls.append(schema.__name__)
                parsed = schema(**fake.queues[schema.__name__].pop(0))
                return {"raw": FakeMessage(""), "parsed": parsed, "parsing_error": None}

        return Bound()


@pytest.fixture
def retrieval(monkeypatch):
    calls = {"vector": [], "graph": []}

    def fake_vector(self, store, emb, query, k):
        calls["vector"].append(query)
        return [hit(f"v{len(calls['vector'])}:1:0")]

    def fake_graph(store, question, k, llm):
        calls["graph"].append(question)
        return GraphResult(
            hits=[hit("g:1:0")],
            facts=[Fact("GRACE EVALUATED_ON Cora", ["g:1:0"])],
            paths=["Paper:GRACE -EVALUATED_ON-> Dataset:Cora"],
            linked=[
                Linked("Method", "grace", "GRACE", "grace"),
                Linked("Method", "gca", "GCA", "gca"),
            ],
        )

    monkeypatch.setattr(agent.Search, "passages", fake_vector)
    monkeypatch.setattr(agent, "graph_retrieve", fake_graph)
    return calls


def run(agent_llm, reply="An answer [1]."):
    llm = FakeLLM(reply)
    result = ask(
        "Q?",
        store=None,
        emb=None,
        llm=llm,
        llm_id="fake/llm",
        top_k=4,
        strategy="agent_pipeline",
        agent_llm=agent_llm,
    )
    return result, llm


def classification(type_, override=None):
    return {"type": type_, "override": override, "reason": "because"}


def test_lookup_uses_vector_and_answers(retrieval):
    agent_llm = ScriptedAgent(
        _Classification=[classification("lookup")], _EvidenceCheck=[{"enough": True}]
    )
    result, llm = run(agent_llm)
    assert retrieval == {"vector": ["Q?"], "graph": []}
    assert not result.refused and result.citations[0].chunk_id == "v1:1:0"
    assert agent_llm.calls == ["_Classification", "_EvidenceCheck"]
    steps = [s["step"] for s in result.trace["retrieval"]["steps"]]
    assert steps == ["classify", "retrieve", "check_evidence"]
    assert result.trace["retrieval"]["plan"] == "vector"
    assert len(llm.calls) == 1


def test_comparison_searches_each_linked_entity(retrieval):
    agent_llm = ScriptedAgent(
        _Classification=[classification("comparison")], _EvidenceCheck=[{"enough": True}]
    )
    result, _ = run(agent_llm)
    assert retrieval["graph"] == ["Q?"]
    assert retrieval["vector"] == ["GRACE: Q?", "GCA: Q?", "Q?"]
    assert result.graph_paths == ["Paper:GRACE -EVALUATED_ON-> Dataset:Cora"]
    assert result.trace["retrieval"]["facts"]  # the graph fact's passage is in the top k


def test_override_replaces_the_default_plan(retrieval):
    agent_llm = ScriptedAgent(
        _Classification=[classification("lookup", override="hybrid")],
        _EvidenceCheck=[{"enough": True}],
    )
    result, _ = run(agent_llm)
    assert retrieval == {"vector": ["Q?"], "graph": ["Q?"]}
    assert result.trace["retrieval"]["plan"] == "hybrid"


def test_replans_with_followup_queries_then_answers(retrieval):
    agent_llm = ScriptedAgent(
        _Classification=[classification("lookup")],
        _EvidenceCheck=[
            {"enough": False, "missing": "datasets", "queries": ["GRACE datasets"]},
            {"enough": True},
        ],
    )
    result, _ = run(agent_llm)
    assert retrieval["vector"] == ["Q?", "GRACE datasets"]
    assert not result.refused
    assert "v2:1:0" in {h.id for h in result.retrieved}


def test_failed_evidence_check_still_lets_the_answer_model_decide(retrieval):
    missing = {"enough": False, "missing": "topic absent", "queries": ["x"]}

    def agent():
        return ScriptedAgent(
            _Classification=[classification("lookup")],
            _EvidenceCheck=[missing] * (MAX_REPLANS + 1),
        )

    first = agent()
    refused, llm = run(first, reply="NOT_SUPPORTED")
    assert first.calls.count("_EvidenceCheck") == MAX_REPLANS + 1
    assert len(llm.calls) == 1  # the best passages still reach the answer model
    assert refused.refused and refused.citations == []
    assert refused.trace["agent"]["evidence_enough"] is False
    answered, _ = run(agent(), reply="Partly answered [1].")
    assert not answered.refused and answered.citations


def test_ask_auto_needs_the_agent_model():
    with pytest.raises(ValueError, match="agent model"):
        ask("Q?", store=None, emb=None, llm=None, llm_id="x", top_k=4, strategy="agent_pipeline")
