import json

from research_agent.answer import AnswerResult, Citation
from research_agent.chat import ChatSession, answer_graph, parse_command, rewrite_question
from research_agent.db import ChunkHit


def hit(cid):
    return ChunkHit(cid, f"text of {cid}", cid.split(":")[0], "Title", "Sec", "method", 1, 1, 0.0)


class Rewriter:
    """Fake agent model for rewriting: returns queued standalone questions."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.prompts = []

    def with_structured_output(self, schema, method=None):
        fake = self

        class Bound:
            def invoke(self, messages):
                fake.prompts.append(messages[1][1])
                return schema(question=fake.replies.pop(0))

        return Bound()


def result(question, answer="GRACE uses Cora [1].", refused=False, linked=()):
    h = hit("p1:1:0")
    cites = [] if refused else [Citation(1, h.id, "p1", "Title", "Sec", "p. 1", h.text)]
    trace = {"retrieval": {"linked_entities": list(linked)}}
    return AnswerResult(question, "agent_pipeline", answer, refused, cites, [h], trace=trace)


def test_first_question_is_not_rewritten():
    llm = Rewriter()
    assert rewrite_question(llm, [], "Which datasets does GRACE use?") == (
        "Which datasets does GRACE use?"
    )
    assert llm.prompts == []


def test_three_turn_follow_ups_use_history(tmp_path):
    asked = []

    def ask(question, strategy):
        asked.append((question, strategy))
        return result(question)

    llm = Rewriter("Which datasets do GRACE and GCA use?", "How many nodes does Cora have?")
    s = ChatSession(ask, llm, tmp_path / "sessions")
    s.ask_question("How do GRACE and GCA generate views?")
    s.ask_question("What datasets do they use?")
    s.strategy = "vector"
    t3 = s.ask_question("How big is the first one?")

    assert [q for q, _ in asked] == [
        "How do GRACE and GCA generate views?",
        "Which datasets do GRACE and GCA use?",
        "How many nodes does Cora have?",
    ]
    assert asked[2][1] == "vector"
    # The rewriter saw the earlier standalone questions and answers.
    assert "User: How do GRACE and GCA generate views?" in llm.prompts[0]
    assert "User: Which datasets do GRACE and GCA use?" in llm.prompts[1]
    assert "Follow-up: How big is the first one?" in llm.prompts[1]
    assert t3.result.trace["rewrite"] == {
        "original": "How big is the first one?",
        "standalone": "How many nodes does Cora have?",
    }


def test_refused_turns_show_as_no_answer_in_history(tmp_path):
    llm = Rewriter("standalone")
    s = ChatSession(lambda q, st: result(q, "", refused=True), llm, tmp_path)
    s.ask_question("first")
    s.ask_question("second")
    assert "Assistant: (no answer)" in llm.prompts[0]


def test_save_and_new(tmp_path):
    s = ChatSession(lambda q, st: result(q), Rewriter("b2"), tmp_path / "sessions")
    assert s.save() is None  # nothing to save yet
    s.ask_question("a")
    s.ask_question("b")
    path = s.new()
    data = json.loads(path.read_text())
    assert [t["question"] for t in data["turns"]] == ["a", "b"]
    assert data["turns"][1]["standalone"] == "b2"
    assert data["turns"][0]["citations"][0]["chunk_id"] == "p1:1:0"
    assert s.turns == [] and s.last is None


def test_parse_command():
    assert parse_command("/strategy  graph ") == ("/strategy", "graph")
    assert parse_command("/WHY") == ("/why", "")
    assert parse_command("what is GRACE?") is None


class GraphStoreFake:
    def entity_catalog(self):
        return [{"label": "Method", "id": "grace", "name": "GRACE", "aliases": []}]

    def expand_paths(self, label, node_id, max_hops, limit):
        node = {"label": "Method", "id": "grace", "name": "GRACE"}
        cora = {"label": "Dataset", "id": "cora", "name": "Cora"}
        ppi = {"label": "Dataset", "id": "ppi", "name": "PPI"}
        return [
            {
                "nodes": [node, cora],
                "rels": [
                    {
                        "type": "EVALUATED_ON",
                        "start": "grace",
                        "end": "cora",
                        "source_chunk_ids": ["p1:1:0"],
                    }
                ],
            },
            {
                "nodes": [node, ppi],
                "rels": [
                    {
                        "type": "EVALUATED_ON",
                        "start": "grace",
                        "end": "ppi",
                        "source_chunk_ids": ["p9:9:9"],
                    }
                ],
            },
        ]

    def chunks_by_ids(self, ids):
        return [hit(i) for i in ids]


def test_answer_graph_keeps_edges_backed_by_used_passages():
    turn_result = result("q", linked=["Method:GRACE"])

    class T:
        result = turn_result

    nb = answer_graph(GraphStoreFake(), T)
    assert [(e.start, e.end) for e in nb.edges] == [("grace", "cora")]
    assert set(nb.nodes) == {"grace", "cora"}


def test_answer_graph_none_without_linked_entities():
    class T:
        result = result("q")

    assert answer_graph(GraphStoreFake(), T) is None
