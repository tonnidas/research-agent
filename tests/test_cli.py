from conftest import FakeEmbedder, FakeExtractor, FakeOpenAlex, FakeStore
from typer.testing import CliRunner

from research_agent.cli import app

runner = CliRunner()


def test_init_requires_corpus(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    result = runner.invoke(app, ["init"])
    assert result.exit_code == 1
    assert "corpus/" in result.output


def test_init_creates_state(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "corpus").mkdir()
    result = runner.invoke(app, ["init"])
    assert (tmp_path / ".research_agent" / "config.yaml").exists()
    assert result.exit_code == 0
    assert "No PDFs" in result.output


def test_init_builds_and_status_reports(tmp_path, monkeypatch, sample_pdf):
    import research_agent.pipeline.run as run_module

    store = FakeStore()
    monkeypatch.setattr(run_module.GraphStore, "connect", classmethod(lambda cls, c: store))
    monkeypatch.setattr(run_module, "embedder", lambda c: FakeEmbedder())
    monkeypatch.setattr(run_module, "OpenAlexClient", lambda mailto=None: FakeOpenAlex())
    monkeypatch.setattr(run_module, "chat_model", lambda c, role: FakeExtractor())
    monkeypatch.chdir(tmp_path)
    (tmp_path / "corpus").mkdir()
    sample_pdf.rename(tmp_path / "corpus" / sample_pdf.name)
    result = runner.invoke(app, ["init"])
    assert result.exit_code == 0, result.output
    result = runner.invoke(app, ["status"])
    assert result.exit_code == 0, result.output
    assert "built: 1" in result.output
    assert "2010.13902" in result.output


def test_status_requires_init(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert runner.invoke(app, ["status"]).exit_code == 1


def test_stub_commands_exit_not_implemented(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for args in (
        ["ask", "q", "--strategy", "graph"],
        ["explore", "x"],
        ["eval", "--strategies", "vector,graph"],
        ["serve"],
        ["ui"],
    ):
        result = runner.invoke(app, args)
        assert result.exit_code == 2, args
        assert "Not implemented" in result.output
