import pytest
from conftest import FakeLLM

from research_agent.db import ChunkHit
from research_agent.explore import find_entity, grouped, neighborhood
from research_agent.retrieval.graph import (
    answer_label,
    format_path,
    graph_retrieve,
    link_entities,
    safe_cypher,
    score_path,
)

CATALOG = [
    {"label": "Method", "id": "gat", "name": "GAT", "aliases": ["GAT", "Graph Attention Networks"]},
    {"label": "Method", "id": "grace", "name": "GRACE", "aliases": ["GRACE"]},
    {"label": "Method", "id": "lp", "name": "LP", "aliases": ["LP"]},
    {
        "label": "Problem",
        "id": "false-negatives",
        "name": "false negatives",
        "aliases": ["false negatives"],
    },
    {
        "label": "Concept",
        "id": "graph-attention",
        "name": "graph attention",
        "aliases": ["graph attention"],
    },
    {
        "label": "Paper",
        "id": "p1",
        "name": "ProGCL: Rethinking Hard Negative Mining",
        "aliases": [],
    },
]


def node(label, id_, name=None):
    return {"label": label, "id": id_, "name": name or id_}


def rel(t, start, end, chunks=(), support=None):
    return {
        "type": t,
        "start": start,
        "end": end,
        "source_chunk_ids": list(chunks),
        "support": support or len(chunks),
    }


def test_link_entities_longest_span_and_short_names():
    linked = link_entities("How do Graph Attention Networks differ from GRACE?", CATALOG)
    assert {(x.label, x.id) for x in linked} == {("Method", "gat"), ("Method", "grace")}
    # "graph attention" is inside the longer match and is not linked separately.
    assert not any(x.id == "graph-attention" for x in linked)
    # Two-letter names need an exact-case whole word.
    assert link_entities("help with lp solvers", CATALOG) == []
    assert [x.id for x in link_entities("Is LP a baseline?", CATALOG)] == ["lp"]


def test_answer_label_uses_the_first_keyword():
    assert answer_label("Which datasets were used by methods that address X?") == "Dataset"
    assert answer_label("Which methods address false negatives?") == "Method"
    assert answer_label("Tell me about GAT") is None


def test_score_prefers_paths_ending_at_the_asked_label():
    to_dataset = {
        "nodes": [
            node("Problem", "fn"),
            node("Method", "m"),
            node("Paper", "p"),
            node("Dataset", "d"),
        ],
        "rels": [
            rel("ADDRESSES", "m", "fn", ["c1"]),
            rel("PROPOSES", "p", "m", ["c2"]),
            rel("EVALUATED_ON", "p", "d", ["c3"]),
        ],
    }
    to_author = {
        "nodes": [
            node("Problem", "fn"),
            node("Method", "m"),
            node("Paper", "p"),
            node("Researcher", "r"),
        ],
        "rels": [
            rel("ADDRESSES", "m", "fn", ["c1"]),
            rel("PROPOSES", "p", "m", ["c2"]),
            rel("AUTHORED", "r", "p"),
        ],
    }
    wanted = {"Dataset", "Method"}
    assert score_path(to_dataset, {"fn"}, wanted, False, "Dataset") > score_path(
        to_author, {"fn"}, wanted, False, "Dataset"
    )
    assert format_path(to_dataset) == (
        "Problem:fn <-ADDRESSES- Method:m <-PROPOSES- Paper:p -EVALUATED_ON-> Dataset:d"
    )


@pytest.mark.parametrize(
    "bad",
    [
        "MATCH (n) DETACH DELETE n",
        "CREATE (n:X) RETURN n",
        "MATCH (n) SET n.x = 1 RETURN n",
        "CALL db.labels()",
        "MATCH (n) RETURN n; MATCH (m) RETURN m",
        "RETURN 1",
    ],
)
def test_safe_cypher_rejects_non_read_queries(bad):
    with pytest.raises(ValueError):
        safe_cypher(bad)


def test_safe_cypher_adds_limit_and_strips_fences():
    assert safe_cypher("```cypher\nMATCH (d:Dataset) RETURN d\n```") == (
        "MATCH (d:Dataset) RETURN d LIMIT 50"
    )
    assert safe_cypher("MATCH (d) RETURN d LIMIT 5").endswith("LIMIT 5")


class GraphStoreFake:
    """Problem <-ADDRESSES- ProGCL <-PROPOSES- Paper -EVALUATED_ON-> Cora."""

    def __init__(self):
        self.read_queries = []
        fn, m, p, d = (
            node("Problem", "false-negatives", "false negatives"),
            node("Method", "progcl", "ProGCL"),
            node("Paper", "p1", "ProGCL paper"),
            node("Dataset", "cora", "Cora"),
        )
        r1 = rel("ADDRESSES", "progcl", "false-negatives", ["p1:1:0"])
        r2 = rel("PROPOSES", "p1", "progcl", ["p1:1:0", "p1:2:0"])
        r3 = rel("EVALUATED_ON", "p1", "cora", ["p1:5:0"])
        self.paths = {
            "false-negatives": [
                {"nodes": [fn, m], "rels": [r1]},
                {"nodes": [fn, m, p], "rels": [r1, r2]},
                {"nodes": [fn, m, p, d], "rels": [r1, r2, r3]},
            ]
        }

    def entity_catalog(self):
        return CATALOG + [{"label": "Dataset", "id": "cora", "name": "Cora", "aliases": []}]

    def expand_paths(self, label, node_id, max_hops, limit):
        return self.paths.get(node_id, [])

    def shortest_paths(self, a, b, max_hops, limit=10):
        return []

    def paths_through(self, a, b, label, max_each=2, limit=50):
        return []

    def front_chunk(self, paper_id):
        return f"{paper_id}:0:0"

    def mention_chunks(self, label, node_id, limit=2):
        return [f"{node_id}-chunk"]

    def chunks_by_ids(self, ids):
        return [
            ChunkHit(i, f"text of {i}", i.split(":")[0], "Title", "Sec", "method", 1, 1, 0.0)
            for i in ids
        ]

    def schema_summary(self):
        return "(:Paper)-[:EVALUATED_ON]->(:Dataset)"

    def run_read_only(self, cypher, params=None, timeout_s=5.0):
        self.read_queries.append(cypher)
        return []


def test_graph_retrieve_follows_paths_to_evidence():
    store = GraphStoreFake()
    r = graph_retrieve(store, "Which datasets evaluate methods that address false negatives?", 8)
    assert [x.id for x in r.linked] == ["false-negatives"]
    assert r.paths[0].endswith("Dataset:Cora")
    assert "p1:5:0" in {h.id for h in r.hits}  # the EVALUATED_ON evidence
    assert any(f.startswith("p1 EVALUATED_ON Cora") or "EVALUATED_ON Cora [" in f for f in r.facts)
    assert r.cypher is None


def test_graph_retrieve_falls_back_to_text2cypher():
    store = GraphStoreFake()

    class CypherLLM(FakeLLM):
        def with_structured_output(self, schema, method=None):
            return self

        def invoke(self, messages):
            from research_agent.retrieval.graph import _Cypher

            return _Cypher(cypher="MATCH (d:Dataset) RETURN d.name AS name")

    r = graph_retrieve(store, "List every dataset", 8, CypherLLM(""))
    assert r.cypher == "MATCH (d:Dataset) RETURN d.name AS name LIMIT 50"
    assert store.read_queries == [r.cypher]


def test_graph_retrieve_reports_bad_generated_cypher():
    store = GraphStoreFake()

    class BadLLM(FakeLLM):
        def with_structured_output(self, schema, method=None):
            return self

        def invoke(self, messages):
            from research_agent.retrieval.graph import _Cypher

            return _Cypher(cypher="MATCH (n) DETACH DELETE n")

    r = graph_retrieve(store, "List every dataset", 8, BadLLM(""))
    assert r.hits == [] and "only read queries" in r.note
    assert store.read_queries == []


def test_explore_finds_entities_and_groups_neighbors():
    found, _ = find_entity(CATALOG, "graph attention networks")
    assert found["id"] == "gat"
    missing, suggestions = find_entity(CATALOG, "GRACEE")
    assert missing is None and suggestions[0]["id"] == "grace"

    store = GraphStoreFake()
    nb = neighborhood(
        store, {"label": "Problem", "id": "false-negatives", "name": "false negatives"}, 3
    )
    groups = grouped(nb)
    assert list(groups) == ["<-ADDRESSES-"]
    assert groups["<-ADDRESSES-"][0][0]["name"] == "ProGCL"
    assert len(nb.nodes) == 4 and len(nb.edges) == 3
