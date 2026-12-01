import pytest
from conftest import MODELS_YAML, FakeEmbedder, FakeExtractor, FakeOpenAlex, FakeStore
from typer.testing import CliRunner

import research_agent.cli as cli
import research_agent.ingest.run as run_module
from research_agent.cli import app
from research_agent.core.checks import CheckResult
from research_agent.core.workspace import Workspace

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
    (tmp_path / "config.yaml").write_text(MODELS_YAML + "chunking: {target_tokens: 300}\n")
    return tmp_path


def test_missing_data_dir_fails_the_checks(tmp_path):
    (tmp_path / "config.yaml").write_text(MODELS_YAML)
    result = runner.invoke(app, ["ingest"])
    assert result.exit_code == 1
    assert "data/ not found" in result.output
    assert "mkdir -p data/corpus" in result.output
    assert not (tmp_path / "data").exists()


def test_missing_config_fails_the_checks(tmp_path):
    (tmp_path / "data").mkdir()
    result = runner.invoke(app, ["ingest"])
    assert result.exit_code == 1
    assert "config.yaml not found" in result.output
    assert "git checkout config.yaml" in result.output


def test_ingest_on_an_empty_corpus_creates_subfolders_only(ready):
    result = runner.invoke(app, ["ingest"])
    assert result.exit_code == 0, result.output
    assert "0 file(s) in data/corpus/" in result.output
    for sub in ("corpus", "cache/parsed", "cache/chunks", "eval/runs"):
        assert (ready / "data" / sub).is_dir()
    assert (ready / "config.yaml").read_text() == MODELS_YAML + "chunking: {target_tokens: 300}\n"


def test_commands_stop_when_a_check_fails(ready, monkeypatch):
    failing = [CheckResult("Neo4j", "fail", "cannot reach", "Start Neo4j: docker compose up -d")]
    monkeypatch.setattr(cli, "run_checks", lambda config: failing)
    result = runner.invoke(app, ["ingest"])
    assert result.exit_code == 1
    assert "How to fix" in result.output and "docker compose up -d" in result.output


def test_ingest_rebuild_allows_an_index_mismatch(ready, monkeypatch):
    mismatch = [CheckResult("Embedding index", "fail", "other model", "ingest --rebuild")]
    monkeypatch.setattr(cli, "run_checks", lambda config: mismatch)
    assert runner.invoke(app, ["ingest"]).exit_code == 1
    assert runner.invoke(app, ["ingest", "--rebuild"]).exit_code == 0


def test_ingest_builds_and_status_reports(ready, monkeypatch, sample_pdf):
    store = FakeStore()
    monkeypatch.setattr(run_module.GraphStore, "connect", classmethod(lambda cls, c: store))
    monkeypatch.setattr(run_module, "embedder", lambda c: FakeEmbedder())
    monkeypatch.setattr(run_module, "OpenAlexClient", lambda mailto=None: FakeOpenAlex())
    monkeypatch.setattr(run_module, "chat_model", lambda c, role: FakeExtractor())
    (ready / "data" / "corpus").mkdir()
    sample_pdf.rename(ready / "data" / "corpus" / sample_pdf.name)
    result = runner.invoke(app, ["ingest"])
    assert result.exit_code == 0, result.output
    result = runner.invoke(app, ["status"])
    assert result.exit_code == 0, result.output
    assert "built: 1" in result.output
    assert "2010.13902" in result.output


def test_status_needs_the_data_dir():
    result = runner.invoke(app, ["status"])
    assert result.exit_code == 1
    assert "mkdir -p data/corpus" in result.output
