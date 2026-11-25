from research_agent.eval.extraction import GoldEdge, score_extraction
from research_agent.pipeline.extract import ChunkExtraction, _Extraction, entity_id, validate

TEXT = (
    "We propose GRACE, which builds on DGI and relies on contrastive learning. "
    "GRACE addresses label scarcity. We evaluate on Cora and Citeseer against GCN."
)
TITLE = "Deep Graph Contrastive Representation Learning"


def run_validate(entities, relations, text=TEXT):
    raw = _Extraction.model_validate({"entities": entities, "relations": relations})
    return validate(raw, text, "2006.04131", TITLE)


def rels(result):
    return {(r.type, r.source.id, r.target.id) for r in result.relations}


def test_valid_relations_kept():
    result = run_validate(
        [
            {"name": "GRACE", "type": "Method"},
            {"name": "DGI", "type": "Method"},
            {"name": "Cora", "type": "Dataset"},
            {"name": "label scarcity", "type": "Problem"},
            {"name": "contrastive learning", "type": "Concept"},
        ],
        [
            {"type": "PROPOSES", "source": "THIS_PAPER", "target": "GRACE"},
            {"type": "EXTENDS", "source": "GRACE", "target": "DGI"},
            {"type": "EVALUATED_ON", "source": "THIS_PAPER", "target": "Cora"},
            {"type": "ADDRESSES", "source": "GRACE", "target": "label scarcity"},
            {"type": "USES", "source": "GRACE", "target": "contrastive learning"},
        ],
    )
    assert rels(result) == {
        ("PROPOSES", "2006.04131", "grace"),
        ("EXTENDS", "grace", "dgi"),
        ("EVALUATED_ON", "2006.04131", "cora"),
        ("ADDRESSES", "grace", "label-scarcity"),
        ("USES", "grace", "contrastive-learning"),
    }
    assert result.dropped == {}


def test_ungrounded_and_mistyped_items_dropped():
    result = run_validate(
        [
            {"name": "GraphSAGE", "type": "Method"},  # not in the text
            {"name": "Cora", "type": "Dataset"},
        ],
        [
            {"type": "PROPOSES", "source": "THIS_PAPER", "target": "Cora"},  # Cora is a Dataset
            {"type": "PROPOSES", "source": "GRACE", "target": "DGI"},  # source must be the paper
            {"type": "COMPARES_WITH", "source": "THIS_PAPER", "target": "GraphSAGE"},
        ],
    )
    assert [e.name for e in result.entities] == ["Cora"]
    assert result.relations == []
    assert result.dropped == {"entity_not_in_text": 1, "relation_endpoint_invalid": 3}


def test_implicit_endpoint_and_paper_aliases():
    result = run_validate(
        [],
        [
            {"type": "COMPARES_WITH", "source": "we", "target": "GCN"},
            {"type": "EVALUATED_ON", "source": TITLE, "target": "Citeseer"},
        ],
    )
    # GCN and Citeseer were not listed as entities but are in the text, so they are added
    # with the type the relation requires.
    assert {(e.label, e.id) for e in result.entities} == {
        ("Method", "gcn"),
        ("Dataset", "citeseer"),
    }
    assert rels(result) == {
        ("COMPARES_WITH", "2006.04131", "gcn"),
        ("EVALUATED_ON", "2006.04131", "citeseer"),
    }


def test_self_loops_and_duplicates_dropped():
    result = run_validate(
        [{"name": "GRACE", "type": "Method"}],
        [
            {"type": "EXTENDS", "source": "GRACE", "target": "GRACE"},
            {"type": "PROPOSES", "source": "THIS_PAPER", "target": "GRACE"},
            {"type": "PROPOSES", "source": "THIS_PAPER", "target": "grace"},
        ],
    )
    assert rels(result) == {("PROPOSES", "2006.04131", "grace")}
    assert result.dropped == {"relation_self_loop": 1}


def test_round_trip():
    result = run_validate(
        [{"name": "GRACE", "type": "Method"}],
        [{"type": "PROPOSES", "source": "THIS_PAPER", "target": "GRACE"}],
    )
    result.chunk_id = "2006.04131:1:0"
    assert ChunkExtraction.from_dict(result.to_dict()) == result


def test_entity_id_normalizes():
    assert entity_id("Graph  Attention\nNetwork") == "graph-attention-network"
    assert entity_id("ProGCL-mix") == "progcl-mix"


def edge(pid, rtype, source, target, aliases=()):
    return {
        "paper_id": pid,
        "type": rtype,
        "source": source,
        "target": target,
        "target_aliases": list(aliases),
    }


def test_score_extraction():
    gold = [
        GoldEdge(paper_id="p1", type="EVALUATED_ON", target="Cora"),
        GoldEdge(paper_id="p1", type="EVALUATED_ON", target="PubMed", aliases=["Pubmed"]),
        GoldEdge(paper_id="p1", type="ADDRESSES", source="GRACE", target="label scarcity"),
    ]
    extracted = [
        edge("p1", "EVALUATED_ON", "p1", "cora"),
        edge("p1", "EVALUATED_ON", "p1", "Pubmed"),
        edge("p1", "EVALUATED_ON", "p1", "Reddit"),  # false positive
        edge("p1", "ADDRESSES", "GRACE", "Label Scarcity"),
        edge("p1", "COMPARES_WITH", "p1", "GCN"),  # type not covered by gold: ignored
        edge("p2", "EVALUATED_ON", "p2", "Cora"),  # paper not covered by gold: ignored
    ]
    scores = score_extraction(gold, extracted)
    ev = scores["by_type"]["EVALUATED_ON"]
    assert (ev["extracted"], ev["gold"]) == (3, 2)
    assert round(ev["precision"], 2) == 0.67 and ev["recall"] == 1.0
    assert scores["by_type"]["ADDRESSES"]["f1"] == 1.0
    assert "COMPARES_WITH" not in scores["by_type"]
    assert [e["target"] for e in scores["false_positives"]] == ["Reddit"]
    assert scores["overall"]["precision"] == 0.75


class _Flaky:
    def __init__(self, failures):
        self.failures = failures
        self.calls = 0

    def with_structured_output(self, schema, method=None):
        return self

    def invoke(self, messages):
        from langchain_core.exceptions import OutputParserException

        self.calls += 1
        if self.calls <= self.failures:
            raise OutputParserException("bad json")
        return _Extraction.model_validate({"entities": [{"name": "GRACE", "type": "Method"}]})


def test_malformed_output_retried_once_then_skipped():
    from research_agent.pipeline.extract import extract_chunk

    chunk = {"id": "p:1:0", "section_title": "1 Intro", "text": TEXT}
    ok = extract_chunk(_Flaky(failures=1), chunk, "p", TITLE)
    assert not ok.skipped and [e.name for e in ok.entities] == ["GRACE"]
    bad = extract_chunk(_Flaky(failures=2), chunk, "p", TITLE)
    assert bad.skipped and bad.dropped == {"invalid_output": 1}


def test_duplicate_rate():
    from research_agent.eval.extraction import duplicate_rate

    gold = [
        GoldEdge(paper_id="p1", type="COMPARES_WITH", target="GCN", aliases=["GCNs"]),
        GoldEdge(paper_id="p2", type="COMPARES_WITH", target="GCN"),
        GoldEdge(paper_id="p1", type="EVALUATED_ON", target="Cora"),
        GoldEdge(paper_id="p1", type="EVALUATED_ON", target="PubMed"),
    ]
    split = [
        {"label": "Method", "id": "gcn", "name": "GCN", "aliases": ["GCN"]},
        {"label": "Method", "id": "gcns", "name": "GCNs", "aliases": ["GCNs"]},
        {"label": "Dataset", "id": "cora", "name": "Cora", "aliases": ["Cora"]},
    ]
    d = duplicate_rate(gold, split)
    assert (d["gold_entities"], d["present"], d["split"]) == (3, 2, 1)
    assert d["rate"] == 0.5
    merged = [
        {"label": "Method", "id": "gcn", "name": "GCN", "aliases": ["GCN", "GCNs"]},
        {"label": "Dataset", "id": "cora", "name": "Cora", "aliases": ["Cora"]},
    ]
    assert duplicate_rate(gold, merged)["rate"] == 0.0
