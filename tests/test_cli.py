import pytest
from conftest import FakeEmbedder, FakeExtractor, FakeOpenAlex, FakeStore
from typer.testing import CliRunner

import research_agent.cli as cli
from research_agent.cli import app
from research_agent.workspace import Workspace

runner = CliRunner()


@pytest.fixture(autouse=True)
def project(tmp_path, monkeypatch):
    """Point the CLI at a temporary project instead of the repo's own data/."""
    monkeypatch.setattr(cli, "current_workspace", lambda: Workspace(tmp_path))
    return tmp_path


def test_init_creates_data_and_config(tmp_path):
    result = runner.invoke(app, ["init"])
    assert result.exit_code == 0
    assert (tmp_path / "config.yaml").exists()
    assert (tmp_path / "data" / "corpus").is_dir()
    assert "No PDFs" in result.output


def test_init_builds_and_status_reports(tmp_path, monkeypatch, sample_pdf):
    import research_agent.pipeline.run as run_module

    store = FakeStore()
    monkeypatch.setattr(run_module.GraphStore, "connect", classmethod(lambda cls, c: store))
    monkeypatch.setattr(run_module, "embedder", lambda c: FakeEmbedder())
    monkeypatch.setattr(run_module, "OpenAlexClient", lambda mailto=None: FakeOpenAlex())
    monkeypatch.setattr(run_module, "chat_model", lambda c, role: FakeExtractor())
    (tmp_path / "data" / "corpus").mkdir(parents=True)
    sample_pdf.rename(tmp_path / "data" / "corpus" / sample_pdf.name)
    result = runner.invoke(app, ["init"])
    assert result.exit_code == 0, result.output
    result = runner.invoke(app, ["status"])
    assert result.exit_code == 0, result.output
    assert "built: 1" in result.output
    assert "2010.13902" in result.output


def test_status_requires_init():
    assert runner.invoke(app, ["status"]).exit_code == 1


def test_stub_commands_exit_not_implemented():
    for args in (["eval", "--strategies", "vector,lightrag"],):
        result = runner.invoke(app, args)
        assert result.exit_code == 2, args
        assert "Not implemented" in result.output
