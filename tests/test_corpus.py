import pytest
from test_graph import GraphStoreFake

from research_agent.core.db import ChunkHit
from research_agent.retrieval import corpus
from research_agent.retrieval.search import Search


def hit(cid):
    return ChunkHit(cid, f"text of {cid}", cid.split(":")[0], "Title", "Sec", "method", 2, 3, 0.5)


class Store(GraphStoreFake):
    """The graph fake from test_graph plus passage search and paper lookups."""

    def __init__(self):
        super().__init__()
        self.rows = [{"name": "Cora", "n": 3}]

    def vector_search(self, vector, k):
        return [hit("p1:5:0"), hit("p1:1:0")][:k]

    def text_search(self, query, k):
        return [hit("p1:1:0")][:k]

    def chunks_by_ids(self, ids):
        known = {"p1:0:0", "p1:1:0", "p1:2:0", "p1:5:0"}
        return [hit(i) for i in ids if i in known]

    def run_read_only(self, cypher, params=None, timeout_s=5.0):
        self.read_queries.append(cypher)
        return self.rows

    def list_papers(self):
        return [{"id": "p1", "title": "ProGCL paper", "year": 2022, "venue": "ICML", "authors": []}]

    def paper_detail(self, paper_id):
        return {"id": "p1", "title": "ProGCL paper", "cites": []} if paper_id == "p1" else None

    def chunk_neighbors(self, chunk_id):
        return ("p1:0:0", None)


class Emb:
    def embed_query(self, text):
        return [0.0]


@pytest.fixture
def c():
    return corpus.Corpus(Store(), Emb(), Search())


def test_search_passages_fuses_and_caps_k(c):
    out = corpus.search_passages(c, "false negatives", k=100)
    # p1:1:0 is in both the vector and keyword lists, so it ranks first.
    assert [p["chunk_id"] for p in out["passages"]] == ["p1:1:0", "p1:5:0"]
    assert out["passages"][0]["pages"] == "pp. 2-3"


def test_search_graph_uses_templates_only(c):
    out = corpus.search_graph(c, "Which datasets evaluate methods for false negatives?")
    assert out["linked_entities"][0]["id"] == "false-negatives"
    assert "p1:5:0" in {p["chunk_id"] for p in out["passages"]}
    assert any("EVALUATED_ON" in f["text"] for f in out["facts"])
    empty = corpus.search_graph(c, "What do papers say about training cost?")
    assert empty["passages"] == [] and empty["note"].startswith("No entity")
    assert c.store.read_queries == []  # no Text2Cypher inside the tool


def test_run_cypher_is_read_only_and_returns_rows(c):
    out = corpus.run_cypher(c, "MATCH (d:Dataset) RETURN d.name AS name")
    assert out["rows"] == [{"name": "Cora", "n": 3}]
    assert out["cypher"].endswith("LIMIT 50")
    for bad in ("MATCH (n) DETACH DELETE n", "CALL db.labels()", "MATCH (n) RETURN n; MATCH (m)"):
        with pytest.raises(ValueError):
            corpus.run_cypher(c, bad)


def test_run_cypher_rejects_unknown_types_and_labels(c):
    with pytest.raises(ValueError, match=r"EVALUATES_ON.*valid types"):
        corpus.run_cypher(c, "MATCH (p:Paper)-[:EVALUATES_ON]->(d:Dataset) RETURN p")
    with pytest.raises(ValueError, match="Datasets"):
        corpus.run_cypher(c, "MATCH (d:Datasets) RETURN d")
    ok = "MATCH p = (:Paper)-[r:EVALUATED_ON*1..2]->(d:Dataset {name: 'Cora'}) RETURN p"
    assert corpus.run_cypher(c, ok)["count"] == 1
    assert corpus.run_cypher(c, "MATCH (c:Chunk)-[:PART_OF]->(:Paper) RETURN c")["count"] == 1


def test_graph_schema_lists_patterns_and_properties(c):
    out = corpus.graph_schema(c)
    assert out["patterns"][0] == "(:Paper)-[:EVALUATED_ON]->(:Dataset)"
    assert "(:Chunk)-[:PART_OF]->(:Paper)" in out["patterns"]
    assert "source_chunk_ids" in out["properties"]["extracted relationships"]


def test_get_passage_with_context(c):
    out = corpus.get_passage(c, "p1:1:0", context=1)
    assert out["text"] == "text of p1:1:0" and "score" not in out
    assert out["before"] == "text of p1:0:0" and out["after"] is None
    with pytest.raises(ValueError, match="no passage"):
        corpus.get_passage(c, "nope:0:0")


def test_papers_entities_and_neighborhood(c):
    assert corpus.list_papers(c)["papers"][0]["id"] == "p1"
    assert corpus.get_paper(c, "p1")["title"] == "ProGCL paper"
    with pytest.raises(ValueError, match="list_papers"):
        corpus.get_paper(c, "p9")
    assert corpus.find_entity(c, "false negatives")["match"]["id"] == "false-negatives"
    nb = corpus.get_neighborhood(c, "false-negatives", "Problem")
    assert nb["edges"] and all("chunk_ids" in e for e in nb["edges"])
    with pytest.raises(ValueError, match="find_entity"):
        corpus.get_neighborhood(c, "nope", "Method")
