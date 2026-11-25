import json

import pytest
from conftest import FakeEmbedder, FakeStore, make_pdf, paper_pages

from research_agent.config import Config
from research_agent.db import EmbeddingMeta
from research_agent.pipeline.run import BuildError, build, paper_statuses
from research_agent.workspace import Manifest, Workspace

ALL = {"parse": 2, "chunk": 2, "embed": 2}
NONE = {"parse": 0, "chunk": 0, "embed": 0}


@pytest.fixture
def ws(tmp_path):
    ws = Workspace(tmp_path)
    ws.corpus_dir.mkdir()
    make_pdf(ws.corpus_dir / "2010.13902.pdf", paper_pages())
    make_pdf(ws.corpus_dir / "2006.04131.pdf", paper_pages())
    ws.create()
    return ws


@pytest.fixture
def run(fake_store, fake_embedder):
    def _run(ws, config=None, embedder=None, **kwargs):
        emb = embedder or fake_embedder
        return build(
            ws,
            config or Config(),
            store_factory=lambda c: fake_store,
            embedder_factory=lambda c: emb,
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
    assert run(ws, config).ran == {"parse": 0, "chunk": 2, "embed": 2}


def test_forced_stage_reruns_downstream(ws, run):
    run(ws)
    assert run(ws, stage="parse").ran == ALL
    assert run(ws, stage="embed").ran == {"parse": 0, "chunk": 0, "embed": 2}


def test_lost_neo4j_data_is_re_embedded(ws, run, fake_store):
    run(ws)
    fake_store.chunks.pop("2006.04131")
    assert run(ws).ran == {"parse": 0, "chunk": 0, "embed": 1}


def test_changed_file_is_rebuilt(ws, run):
    run(ws)
    pages = paper_pages()
    pages[0].append(("A new paragraph about edge dropping.", 10))
    make_pdf(ws.corpus_dir / "2006.04131.pdf", pages)
    assert run(ws).ran == {"parse": 1, "chunk": 1, "embed": 1}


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
    assert report.ran == {"parse": 0, "chunk": 0, "embed": 2}
    assert fake_store.dropped == 1
    assert fake_store.meta == EmbeddingMeta("fake/other", 8)


def test_unreachable_store_stops_build(ws):
    from research_agent.db import StoreError

    def broken(config):
        raise StoreError("cannot connect")

    with pytest.raises(BuildError, match="cannot connect"):
        build(ws, Config(), store_factory=broken, embedder_factory=lambda c: FakeEmbedder())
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
    assert run(ws, limit=1).ran == {"parse": 1, "chunk": 1, "embed": 1}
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
        "corpus/2006.04131.pdf": ["chunk", "embed", "parse"],
        "corpus/2010.13902.pdf": ["parse"],
    }

    monkeypatch.setattr(run_module, "chunk_paper", real)
    assert run(ws).ran == {"parse": 0, "chunk": 1, "embed": 1}


def test_unknown_stage(ws, run):
    with pytest.raises(ValueError):
        run(ws, stage="extract")


def test_fake_store_is_fresh_per_test():
    assert FakeStore().meta is None
