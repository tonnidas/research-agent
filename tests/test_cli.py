import pytest
from conftest import FakeEmbedder, FakeExtractor, FakeOpenAlex, FakeStore
from typer.testing import CliRunner

import research_agent.cli as cli
from research_agent.checks import CheckResult
from research_agent.cli import app
from research_agent.workspace import Workspace

runner = CliRunner()


@pytest.fixture(autouse=True)
def project(tmp_path, monkeypatch):
    """Point the CLI at a temporary project instead of the repo's own data/.

    The service checks are stubbed so the tests do not depend on Neo4j or Ollama.
    """
    monkeypatch.setattr(cli, "current_workspace", lambda: Workspace(tmp_path))
    monkeypatch.setattr(cli, "run_checks", lambda config: [])
    return tmp_path


@pytest.fixture
def ready(tmp_path):
    """A project with data/ and a config.yaml, as after a clone plus mkdir -p data."""
    (tmp_path / "data").mkdir()
    (tmp_path / "config.yaml").write_text("chunking: {target_tokens: 300}\n")
    return tmp_path


def test_missing_data_dir_fails_the_checks(tmp_path):
    (tmp_path / "config.yaml").write_text("")
    result = runner.invoke(app, ["init"])
    assert result.exit_code == 1
    assert "data/ not found" in result.output
    assert "mkdir -p data/corpus" in result.output
    assert not (tmp_path / "data").exists()


def test_missing_config_fails_the_checks(tmp_path):
    (tmp_path / "data").mkdir()
    result = runner.invoke(app, ["sync"])
    assert result.exit_code == 1
    assert "config.yaml not found" in result.output
    assert "git checkout config.yaml" in result.output


def test_init_creates_subfolders_only(ready):
    result = runner.invoke(app, ["init"])
    assert result.exit_code == 0, result.output
    assert "No PDFs" in result.output
    for sub in ("corpus", "cache/parsed", "cache/chunks", "eval/runs"):
        assert (ready / "data" / sub).is_dir()
    assert (ready / "config.yaml").read_text() == "chunking: {target_tokens: 300}\n"


def test_commands_stop_when_a_check_fails(ready, monkeypatch):
    failing = [CheckResult("Neo4j", "fail", "cannot reach", "Start Neo4j: docker compose up -d")]
    monkeypatch.setattr(cli, "run_checks", lambda config: failing)
    result = runner.invoke(app, ["sync"])
    assert result.exit_code == 1
    assert "How to fix" in result.output and "docker compose up -d" in result.output


def test_init_stage_embed_allows_an_index_mismatch(ready, monkeypatch):
    mismatch = [CheckResult("Embedding index", "fail", "other model", "init --stage embed")]
    monkeypatch.setattr(cli, "run_checks", lambda config: mismatch)
    assert runner.invoke(app, ["init"]).exit_code == 1
    assert runner.invoke(app, ["init", "--stage", "embed"]).exit_code == 0


def test_init_builds_and_status_reports(ready, monkeypatch, sample_pdf):
    import research_agent.pipeline.run as run_module

    store = FakeStore()
    monkeypatch.setattr(run_module.GraphStore, "connect", classmethod(lambda cls, c: store))
    monkeypatch.setattr(run_module, "embedder", lambda c: FakeEmbedder())
    monkeypatch.setattr(run_module, "OpenAlexClient", lambda mailto=None: FakeOpenAlex())
    monkeypatch.setattr(run_module, "chat_model", lambda c, role: FakeExtractor())
    (ready / "data" / "corpus").mkdir()
    sample_pdf.rename(ready / "data" / "corpus" / sample_pdf.name)
    result = runner.invoke(app, ["init"])
    assert result.exit_code == 0, result.output
    result = runner.invoke(app, ["status"])
    assert result.exit_code == 0, result.output
    assert "built: 1" in result.output
    assert "2010.13902" in result.output


def test_init_lightrag_indexes_after_the_build(ready, monkeypatch, sample_pdf):
    import research_agent.pipeline.run as run_module
    import research_agent.retrieval.lightrag as lightrag_module

    store = FakeStore()
    monkeypatch.setattr(run_module.GraphStore, "connect", classmethod(lambda cls, c: store))
    monkeypatch.setattr(run_module, "embedder", lambda c: FakeEmbedder())
    monkeypatch.setattr(run_module, "OpenAlexClient", lambda mailto=None: FakeOpenAlex())
    monkeypatch.setattr(run_module, "chat_model", lambda c, role: FakeExtractor())
    monkeypatch.setattr(cli, "embedder", lambda c: FakeEmbedder())
    monkeypatch.setattr(cli, "chat_model", lambda c, role: FakeExtractor())
    events = []

    class FakeIndex:
        def __init__(self, ws, llm, emb):
            events.append("open")

        def chunks(self):
            return [{"id": "x:1:0", "text": "t"}]

        def build(self):
            events.append("build")
            return {"seconds": 0.1, "calls": 2, "input_tokens": 10, "output_tokens": 5}

        def close(self):
            events.append("close")

    monkeypatch.setattr(lightrag_module, "LightRAGIndex", FakeIndex)
    (ready / "data" / "corpus").mkdir()
    sample_pdf.rename(ready / "data" / "corpus" / sample_pdf.name)
    assert runner.invoke(app, ["init"]).exit_code == 0
    assert events == []  # off unless asked for
    result = runner.invoke(app, ["init", "--lightrag"])
    assert result.exit_code == 0, result.output
    assert events == ["open", "build", "close"]
    assert "LightRAG done" in result.output and "2 LLM calls" in result.output


def test_status_needs_the_data_dir():
    result = runner.invoke(app, ["status"])
    assert result.exit_code == 1
    assert "mkdir -p data/corpus" in result.output
