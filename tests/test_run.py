import json

import pytest
from conftest import FakeEmbedder, FakeExtractor, FakeStore, make_pdf, paper_pages

from research_agent.config import Config, ModelRef
from research_agent.db import EmbeddingMeta
from research_agent.pipeline.run import BuildError, build, paper_statuses
from research_agent.workspace import Manifest, Workspace

ALL = {"parse": 2, "chunk": 2, "embed": 2, "metadata": 2, "extract": 2}
NONE = {"parse": 0, "chunk": 0, "embed": 0, "metadata": 0, "extract": 0}


@pytest.fixture
def ws(tmp_path):
    ws = Workspace(tmp_path)
    ws.corpus_dir.mkdir(parents=True)
    make_pdf(ws.corpus_dir / "2010.13902.pdf", paper_pages())
    make_pdf(ws.corpus_dir / "2006.04131.pdf", paper_pages())
    ws.data_dir.mkdir(parents=True, exist_ok=True)
    ws.ensure_subdirs()
    return ws


@pytest.fixture
def run(fake_store, fake_embedder, fake_openalex, fake_extractor):
    def _run(ws, config=None, embedder=None, **kwargs):
        emb = embedder or fake_embedder
        return build(
            ws,
            config or Config(),
            store_factory=lambda c: fake_store,
            embedder_factory=lambda c: emb,
            metadata_client_factory=lambda c: fake_openalex,
            extractor_factory=lambda c: fake_extractor,
            **kwargs,
        )

    return _run


def test_first_build_then_skip(ws, run, fake_store):
    report = run(ws)
    assert report.ran == ALL
    assert not report.failed
    chunks = json.loads((ws.chunks_dir / "2010.13902.json").read_text())
    assert chunks and chunks[0]["id"].startswith("2010.13902:")
    assert fake_store.paper_chunk_count("2010.13902") == len(chunks)
    assert fake_store.meta == EmbeddingMeta("fake/embedder", 16)

    again = run(ws)
    assert again.ran == NONE
    assert again.skipped == ALL
    assert all(s.state == "built" for s in paper_statuses(ws, Config()))


def test_chunk_config_change_reruns_chunk_and_embed(ws, run):
    run(ws)
    config = Config()
    config.chunking.target_tokens = 120
    assert run(ws, config).ran == {"parse": 0, "chunk": 2, "embed": 2, "metadata": 0, "extract": 2}


def test_forced_stage_reruns_downstream(ws, run):
    run(ws)
    assert run(ws, stage="parse").ran == ALL
    assert run(ws, stage="embed").ran == {
        "parse": 0,
        "chunk": 0,
        "embed": 2,
        "metadata": 2,
        "extract": 2,
    }


def test_lost_neo4j_data_is_re_embedded(ws, run, fake_store):
    run(ws)
    fake_store.chunks.pop("2006.04131")
    report = run(ws)
    assert report.ran == {"parse": 0, "chunk": 0, "embed": 1, "metadata": 0, "extract": 0}
    # New chunk nodes lose their MENTIONED_IN edges, so the graph is rewritten from cache.
    assert report.papers_written == 1


def test_changed_file_is_rebuilt(ws, run):
    run(ws)
    pages = paper_pages()
    pages[0].append(("A new paragraph about edge dropping.", 10))
    make_pdf(ws.corpus_dir / "2006.04131.pdf", pages)
    assert run(ws).ran == {"parse": 1, "chunk": 1, "embed": 1, "metadata": 1, "extract": 1}


def test_embedding_model_change_is_refused(ws, run):
    run(ws)
    other = FakeEmbedder("fake/other", dim=8)
    with pytest.raises(BuildError, match="cannot be mixed"):
        run(ws, embedder=other)
    # Partial re-embeds would mix models, so --limit also refuses.
    with pytest.raises(BuildError):
        run(ws, embedder=other, stage="embed", limit=1)


def test_embedding_model_change_with_full_reembed(ws, run, fake_store):
    run(ws)
    other = FakeEmbedder("fake/other", dim=8)
    report = run(ws, embedder=other, stage="embed")
    assert report.ran == {"parse": 0, "chunk": 0, "embed": 2, "metadata": 2, "extract": 2}
    assert fake_store.dropped == 1
    assert fake_store.meta == EmbeddingMeta("fake/other", 8)


def test_unreachable_store_stops_build(ws):
    from research_agent.db import StoreError

    def broken(config):
        raise StoreError("cannot connect")

    with pytest.raises(BuildError, match="cannot connect"):
        build(
            ws,
            Config(),
            store_factory=broken,
            embedder_factory=lambda c: FakeEmbedder(),
            metadata_client_factory=lambda c: None,
            extractor_factory=lambda c: FakeExtractor(),
        )
    # Parse and chunk for the first file were saved before the stop.
    manifest = Manifest.load(ws.manifest_path)
    assert sorted(manifest.papers["corpus/2006.04131.pdf"]["stages"]) == ["chunk", "parse"]


def test_bad_pdf_is_recorded_and_others_continue(ws, run):
    (ws.corpus_dir / "broken.pdf").write_bytes(b"not a pdf")
    report = run(ws)
    assert report.ran["embed"] == 2
    assert [key for key, _ in report.failed] == ["corpus/broken.pdf"]
    states = {s.key: s.state for s in paper_statuses(ws, Config())}
    assert states["corpus/broken.pdf"] == "failed"


def test_limit_and_rebuild(ws, run):
    assert run(ws, limit=1).ran == {"parse": 1, "chunk": 1, "embed": 1, "metadata": 1, "extract": 1}
    assert run(ws, rebuild=True).ran == ALL


def test_removed_file_shows_missing(ws, run):
    run(ws)
    (ws.corpus_dir / "2006.04131.pdf").unlink()
    states = {s.key: s.state for s in paper_statuses(ws, Config())}
    assert states["corpus/2006.04131.pdf"] == "missing"


def test_interrupted_build_resumes(ws, run, monkeypatch):
    import research_agent.pipeline.run as run_module

    real = run_module.chunk_paper
    calls = {"n": 0}

    def flaky(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 2:
            raise KeyboardInterrupt
        return real(*args, **kwargs)

    monkeypatch.setattr(run_module, "chunk_paper", flaky)
    with pytest.raises(KeyboardInterrupt):
        run(ws)
    # The first file finished every stage; the second finished parse only.
    manifest = Manifest.load(ws.manifest_path)
    stages = {k: sorted(v["stages"]) for k, v in manifest.papers.items()}
    assert stages == {
        "corpus/2006.04131.pdf": ["chunk", "embed", "extract", "metadata", "parse"],
        "corpus/2010.13902.pdf": ["parse"],
    }

    monkeypatch.setattr(run_module, "chunk_paper", real)
    assert run(ws).ran == {"parse": 0, "chunk": 1, "embed": 1, "metadata": 1, "extract": 1}


def test_unknown_stage(ws, run):
    with pytest.raises(ValueError):
        run(ws, stage="index")


def test_fake_store_is_fresh_per_test():
    assert FakeStore().meta is None


def test_metadata_cached_and_rewritten_without_refetch(ws, run, fake_store, fake_openalex):
    report = run(ws)
    assert sorted(fake_openalex.lookups) == ["2006.04131", "2010.13902"]
    assert report.graph["researchers"] == 1 and report.graph["authored"] == 2
    assert (ws.metadata_dir / "2006.04131.json").exists()

    # Neo4j lost the metadata: it is rewritten from the cache, not fetched again.
    fake_store.metadata.pop("2006.04131")
    assert run(ws).ran["metadata"] == 1
    assert len(fake_openalex.lookups) == 2

    # Forcing the stage fetches again.
    run(ws, stage="metadata")
    assert len(fake_openalex.lookups) == 4


def test_metadata_not_found_is_recorded(ws, fake_store, fake_embedder):
    from conftest import FakeOpenAlex

    oa = FakeOpenAlex(not_found={"2006.04131"})
    build(
        ws,
        Config(),
        store_factory=lambda c: fake_store,
        embedder_factory=lambda c: fake_embedder,
        metadata_client_factory=lambda c: oa,
        extractor_factory=lambda c: FakeExtractor(),
    )
    assert fake_store.paper_metadata_status("2006.04131") == "not_found"
    assert fake_store.paper_metadata_status("2010.13902") == "found"
    assert all(s.state == "built" for s in paper_statuses(ws, Config()))


def test_metadata_disabled(ws, run, fake_openalex):
    config = Config()
    config.metadata.enabled = False
    report = build(
        ws,
        config,
        store_factory=lambda c: FakeStore(),
        embedder_factory=lambda c: FakeEmbedder(),
        metadata_client_factory=lambda c: fake_openalex,
        extractor_factory=lambda c: FakeExtractor(),
    )
    assert report.ran["metadata"] == 0 and report.skipped["metadata"] == 2
    assert fake_openalex.lookups == []
    assert all(s.state == "built" for s in paper_statuses(ws, config))


def test_citations_found_from_reference_titles(tmp_path, fake_store, fake_embedder, fake_openalex):
    ws = Workspace(tmp_path)
    ws.corpus_dir.mkdir(parents=True)
    cited = paper_pages()
    cited[0][0] = ("Adaptive Views for Graph Contrastive Learning", 17)
    citing = paper_pages()
    citing[2][-1] = ("[1] B. Author. Adaptive views for graph contrastive learning. 2021.", 10)
    make_pdf(ws.corpus_dir / "2101.00001.pdf", cited)
    make_pdf(ws.corpus_dir / "2101.00002.pdf", citing)
    report = build(
        ws,
        Config(),
        store_factory=lambda c: fake_store,
        embedder_factory=lambda c: fake_embedder,
        metadata_client_factory=lambda c: fake_openalex,
        extractor_factory=lambda c: FakeExtractor(),
    )
    assert report.citations == 1
    assert fake_store.citations == [("2101.00002", "2101.00001", "reference_title")]


def test_extraction_writes_grounded_items_with_provenance(ws, run, fake_store, fake_extractor):
    report = run(ws)
    assert report.ran["extract"] == 2
    edges = fake_store.extracted_edges()
    assert edges and all(e["chunks"] for e in fake_store.extraction_rows())
    # The fake also returns an ungrounded entity and relation; both are dropped.
    names = {
        e["name"] for rows in fake_store.extractions.values() for x in rows for e in x["entities"]
    }
    assert "Hallucinated Net" not in names
    manifest = Manifest.load(ws.manifest_path)
    stats = manifest.papers["corpus/2006.04131.pdf"]["stats"]["extraction"]
    assert stats["dropped"]["entity_not_in_text"] > 0


def test_extraction_cache_reused_unless_stage_forced(ws, run, fake_extractor):
    run(ws)
    calls = fake_extractor.calls
    assert calls > 0
    run(ws, stage="embed")  # downstream extract is rewritten from the cache
    assert fake_extractor.calls == calls
    run(ws, stage="extract")  # the named stage calls the LLM again
    assert fake_extractor.calls == 2 * calls


def test_model_change_keeps_existing_extraction(ws, run, fake_store, fake_extractor):
    run(ws)
    calls = fake_extractor.calls
    assert set(fake_store.extracted_by.values()) == {"ollama/gemma4:12b-mlx"}
    config = Config()
    config.models.extractor = ModelRef(provider="bedrock_converse", model="other.model")
    report = run(ws, config)
    assert fake_extractor.calls == calls
    assert report.ran == NONE
    # Results keep the model that produced them.
    assert set(fake_store.extracted_by.values()) == {"ollama/gemma4:12b-mlx"}


def test_extraction_resumes_mid_paper(ws, run, fake_extractor):
    fake_extractor.fail_after = 2
    report = run(ws)
    assert [k for k, _ in report.failed] == ["corpus/2006.04131.pdf", "corpus/2010.13902.pdf"]
    fake_extractor.fail_after = None
    total = sum(
        1
        for f in ws.chunks_dir.glob("*.json")
        for c in json.loads(f.read_text())
        if c["section_kind"] in Config().extraction.section_kinds
    )
    report = run(ws)
    assert not report.failed
    # The 2 chunks extracted before the failure were not sent again.
    assert fake_extractor.calls == total


def test_extraction_disabled(ws, run, fake_extractor):
    config = Config()
    config.extraction.enabled = False
    report = run(ws, config)
    assert report.ran["extract"] == 0 and fake_extractor.calls == 0
    assert all(s.state == "built" for s in paper_statuses(ws, config))


def test_resolution_merges_variants_and_rewrites_only_changed_papers(ws, run, fake_store):
    report = run(ws)
    assert report.resolution["mentions"] >= 2
    assert report.papers_written == 2
    again = run(ws)
    assert again.papers_written == 0  # nothing changed
    assert run(ws, stage="resolve").papers_written == 2


def test_resolution_disabled_keeps_every_name(ws, run):
    config = Config()
    config.resolution.enabled = False
    report = run(ws, config)
    assert report.resolution["mentions"] == report.resolution["entities"]


def test_sync_removes_deleted_files_and_builds_new_ones(
    ws, fake_store, fake_embedder, fake_openalex, fake_extractor
):
    from research_agent.pipeline.run import sync
    from research_agent.workspace import cache_name

    factories = dict(
        store_factory=lambda c: fake_store,
        embedder_factory=lambda c: fake_embedder,
        metadata_client_factory=lambda c: fake_openalex,
        extractor_factory=lambda c: fake_extractor,
    )
    build(ws, Config(), **factories)
    assert set(fake_store.papers) == {"2010.13902", "2006.04131"}

    (ws.corpus_dir / "2010.13902.pdf").unlink()
    make_pdf(ws.corpus_dir / "2101.00003.pdf", paper_pages())
    report = sync(ws, Config(), **factories)

    assert report.removed == ["corpus/2010.13902.pdf"]
    assert fake_store.deleted == ["2010.13902"]
    assert set(fake_store.papers) == {"2006.04131", "2101.00003"}
    assert report.ran["parse"] == 1  # only the new file
    manifest = Manifest.load(ws.manifest_path)
    assert "corpus/2010.13902.pdf" not in manifest.papers
    for folder in (ws.parsed_dir, ws.chunks_dir, ws.extraction_dir):
        assert not (folder / cache_name("2010.13902")).exists()

    again = sync(ws, Config(), **factories)
    assert again.removed == [] and again.ran == NONE
