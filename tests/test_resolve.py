from research_agent.pipeline.extract import ChunkExtraction, Entity, Relation, entity_id
from research_agent.pipeline.resolve import (
    abbreviation_pairs,
    apply,
    best_long_form,
    compact,
    identity,
    resolve,
)

PAPER = Entity("Paper", "p1", "A Paper")


def ent(label, name):
    return Entity(label, entity_id(name), name)


def chunk(cid, *entities, relations=()):
    return ChunkExtraction(cid, list(entities), list(relations))


def test_best_long_form():
    assert best_long_form("GAT", "we use Graph Attention Networks") == "Graph Attention Networks"
    assert best_long_form("GCNs", "Graph Convolutional Networks") == "Graph Convolutional Networks"
    assert best_long_form("MVGRL", "Multi-View Graph Representation Learning") is not None
    assert best_long_form("2017", "Hamilton et al.") is None
    assert best_long_form("XYZ", "graph attention networks") is None


def test_abbreviation_pairs_drop_ambiguous_long_forms():
    texts = [
        "We build on Deep Graph Infomax (DGI) and graph contrastive learning (GCL).",
        "Our framework, graph contrastive learning (GraphCL), differs.",
    ]
    pairs = abbreviation_pairs(texts)
    assert ("dgi", compact("Deep Graph Infomax")) in pairs
    assert not any(long == compact("graph contrastive learning") for _, long in pairs)


def test_rules_merge_variants_plurals_and_defined_abbreviations():
    xs = [
        chunk("p1:0:0", ent("Method", "GCN"), ent("Method", "GCNs"), ent("Method", "GAT")),
        chunk("p1:1:0", ent("Method", "Graph Attention Networks"), ent("Dataset", "CIFAR-10")),
        chunk(
            "p2:0:0",
            ent("Method", "GraphSAGE-mean"),
            ent("Dataset", "CIFAR10"),
            ent("Method", "GraphSAGE-pool"),
        ),
    ]
    texts = {"p1:1:0": "Graph Attention Networks (GAT) stack masked attention layers."}
    r = resolve(xs, texts)
    m = r.mapping
    assert m[("Method", "gcn")] is m[("Method", "gcns")]
    assert m[("Method", "gat")] is m[("Method", "graph-attention-networks")]
    assert m[("Dataset", "cifar-10")] is m[("Dataset", "cifar10")]
    assert m[("Method", "graphsage-mean")] is not m[("Method", "graphsage-pool")]
    assert set(m[("Method", "gat")].aliases) == {"GAT", "Graph Attention Networks"}
    assert r.stats["entities"] == 5


def test_labels_are_never_merged_across():
    xs = [chunk("p1:0:0", ent("Method", "InfoNCE"), ent("Concept", "InfoNCE"))]
    r = resolve(xs, {})
    assert r.mapping[("Method", "infonce")] is not r.mapping[("Concept", "infonce")]


class _Judge:
    def __init__(self, same):
        self.same = same
        self.calls = 0

    def with_structured_output(self, schema, method=None):
        return self

    def invoke(self, messages):
        from research_agent.pipeline.resolve import _Decision

        self.calls += 1
        return _Decision(same=self.same)


def _embed_same(names):
    return [[1.0, 0.0] for _ in names]


def test_llm_confirms_candidates_and_decisions_are_cached():
    xs = [chunk("p1:0:0", ent("Method", "Infomax"), ent("Method", "Deep Graph Infomax"))]
    cache = {}
    judge = _Judge(same=True)
    r = resolve(xs, {}, embed=_embed_same, llm=lambda: judge, decision_cache=cache)
    assert r.mapping[("Method", "infomax")] is r.mapping[("Method", "deep-graph-infomax")]
    assert judge.calls == 1 and r.stats["llm"] == 1

    def no_model():
        raise AssertionError("model built although every decision is cached")

    resolve(xs, {}, embed=_embed_same, llm=no_model, decision_cache=cache)


def test_llm_rejection_keeps_entities_apart():
    xs = [chunk("p1:0:0", ent("Method", "GraphSAGE-mean"), ent("Method", "GraphSAGE-pool"))]
    r = resolve(xs, {}, embed=_embed_same, llm=lambda: _Judge(same=False))
    assert r.stats["entities"] == 2 and r.stats["llm_rejected"] == 1


def test_apply_rewrites_ids_and_drops_new_self_loops():
    gcn, gcns = ent("Method", "GCN"), ent("Method", "GCNs")
    x = chunk(
        "p1:0:0",
        gcn,
        gcns,
        relations=[
            Relation("COMPARES_WITH", PAPER, gcns),
            Relation("EXTENDS", gcns, gcn),  # becomes GCN -> GCN after merging
        ],
    )
    r = resolve([x], {})
    out = apply(x, r)
    assert {e.id for e in out.entities} == {"gcn"}
    assert [(rel.type, rel.target.id) for rel in out.relations] == [("COMPARES_WITH", "gcn")]


def test_identity_keeps_every_name():
    xs = [chunk("p1:0:0", ent("Method", "GCN"), ent("Method", "GCNs"))]
    r = identity(xs)
    assert r.stats == {"mentions": 2, "entities": 2}


def test_family_variants_are_not_sent_to_the_llm():
    from research_agent.pipeline.resolve import is_family_variant

    assert is_family_variant("GCA", "GCA–T")
    assert is_family_variant("ProGCL", "ProGCLweight")
    assert is_family_variant("GraphSAGE", "GraphSAGE-mean")
    assert not is_family_variant("Chebyshev", "Chebyshev filter")
    xs = [chunk("p1:0:0", ent("Method", "GCA"), ent("Method", "GCA-T"))]
    judge = _Judge(same=True)
    r = resolve(xs, {}, embed=_embed_same, llm=lambda: judge)
    assert judge.calls == 0 and r.stats["family_rejected"] == 1
