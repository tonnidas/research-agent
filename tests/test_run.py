import json

import pytest
from conftest import make_pdf, paper_pages

from research_agent.config import Config
from research_agent.pipeline.run import build, paper_statuses
from research_agent.workspace import Manifest, Workspace


@pytest.fixture
def ws(tmp_path):
    ws = Workspace(tmp_path)
    ws.corpus_dir.mkdir()
    make_pdf(ws.corpus_dir / "2010.13902.pdf", paper_pages())
    make_pdf(ws.corpus_dir / "2006.04131.pdf", paper_pages())
    ws.create()
    return ws


def test_first_build_then_skip(ws):
    report = build(ws, Config())
    assert report.ran == {"parse": 2, "chunk": 2}
    assert not report.failed
    chunks = json.loads((ws.chunks_dir / "2010.13902.json").read_text())
    assert chunks and chunks[0]["id"].startswith("2010.13902:")

    again = build(ws, Config())
    assert again.ran == {"parse": 0, "chunk": 0}
    assert again.skipped == {"parse": 2, "chunk": 2}
    assert all(s.state == "built" for s in paper_statuses(ws, Config()))


def test_chunk_config_change_reruns_only_chunk(ws):
    build(ws, Config())
    config = Config()
    config.chunking.target_tokens = 120
    report = build(ws, config)
    assert report.ran == {"parse": 0, "chunk": 2}


def test_forced_stage_reruns_downstream(ws):
    build(ws, Config())
    report = build(ws, Config(), stage="parse")
    assert report.ran == {"parse": 2, "chunk": 2}


def test_changed_file_is_rebuilt(ws):
    build(ws, Config())
    pages = paper_pages()
    pages[0].append(("A new paragraph about edge dropping.", 10))
    make_pdf(ws.corpus_dir / "2006.04131.pdf", pages)
    report = build(ws, Config())
    assert report.ran == {"parse": 1, "chunk": 1}


def test_bad_pdf_is_recorded_and_others_continue(ws):
    (ws.corpus_dir / "broken.pdf").write_bytes(b"not a pdf")
    report = build(ws, Config())
    assert report.ran["chunk"] == 2
    assert [key for key, _ in report.failed] == ["corpus/broken.pdf"]
    states = {s.key: s.state for s in paper_statuses(ws, Config())}
    assert states["corpus/broken.pdf"] == "failed"


def test_limit_and_rebuild(ws):
    assert build(ws, Config(), limit=1).ran == {"parse": 1, "chunk": 1}
    report = build(ws, Config(), rebuild=True)
    assert report.ran == {"parse": 2, "chunk": 2}


def test_removed_file_shows_missing(ws):
    build(ws, Config())
    (ws.corpus_dir / "2006.04131.pdf").unlink()
    states = {s.key: s.state for s in paper_statuses(ws, Config())}
    assert states["corpus/2006.04131.pdf"] == "missing"


def test_interrupted_build_resumes(ws, monkeypatch):
    import research_agent.pipeline.run as run

    real = run.chunk_paper
    calls = {"n": 0}

    def flaky(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 2:
            raise KeyboardInterrupt
        return real(*args, **kwargs)

    monkeypatch.setattr(run, "chunk_paper", flaky)
    with pytest.raises(KeyboardInterrupt):
        build(ws, Config())
    # The first file finished both stages; the second finished parse only.
    manifest = Manifest.load(ws.manifest_path)
    stages = {k: sorted(v["stages"]) for k, v in manifest.papers.items()}
    assert stages == {
        "corpus/2006.04131.pdf": ["chunk", "parse"],
        "corpus/2010.13902.pdf": ["parse"],
    }

    monkeypatch.setattr(run, "chunk_paper", real)
    report = build(ws, Config())
    assert report.ran == {"parse": 0, "chunk": 1}


def test_unknown_stage(ws):
    with pytest.raises(ValueError):
        build(ws, Config(), stage="embed")
