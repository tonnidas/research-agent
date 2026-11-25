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
    assert result.exit_code == 2  # pipeline not implemented until M1


def test_stub_commands_exit_not_implemented(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for args in (["status"], ["ask", "q"], ["explore", "x"], ["eval"], ["serve"], ["ui"]):
        result = runner.invoke(app, args)
        assert result.exit_code == 2, args
        assert "Not implemented" in result.output
