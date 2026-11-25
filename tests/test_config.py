import pytest

from research_agent.config import Config, ConfigError, load_config, write_default_config
from research_agent.workspace import Workspace


def test_missing_file_returns_defaults(tmp_path):
    config = load_config(tmp_path / "nope.yaml")
    assert config == Config()
    assert config.models.embeddings.model == "nomic-embed-text"


def test_default_config_round_trips(tmp_path):
    path = tmp_path / "config.yaml"
    write_default_config(path)
    assert load_config(path) == Config()


def test_partial_config_keeps_other_defaults(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("models:\n  judge: {provider: anthropic, model: some-model}\n")
    config = load_config(path)
    assert config.models.judge.provider == "anthropic"
    assert config.models.answer.model == "gemma4:12b-mlx"


@pytest.mark.parametrize(
    "text",
    [
        "models:\n  judge: {provider: bogus, model: x}\n",  # unknown provider
        "neo4j:\n  urii: bolt://x\n",  # typo in key
        "chunking:\n  target_tokens: 0\n",  # out of range
        "models: [unclosed\n",  # invalid YAML
    ],
)
def test_invalid_config_raises(tmp_path, text):
    path = tmp_path / "config.yaml"
    path.write_text(text)
    with pytest.raises(ConfigError):
        load_config(path)


def test_workspace_create_is_idempotent(tmp_path):
    ws = Workspace(tmp_path)
    assert ws.create() is True
    assert ws.config_path.exists()
    assert (ws.state_dir / "cache" / "chunks").is_dir()
    ws.config_path.write_text("chunking: {target_tokens: 300}\n")
    assert ws.create() is False
    assert "300" in ws.config_path.read_text()
