import pytest

from research_agent.config import Config, ConfigError, load_config
from research_agent.workspace import REPO_ROOT, Workspace


def test_missing_file_returns_defaults(tmp_path):
    config = load_config(tmp_path / "nope.yaml")
    assert config == Config()
    assert config.models.embeddings.model == "nomic-embed-text"


def test_committed_config_is_valid():
    config = load_config(REPO_ROOT / "config.yaml")
    assert config.models.embeddings.provider == "ollama"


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


def test_subdirs_need_data_and_no_config_is_written(tmp_path):
    ws = Workspace(tmp_path)
    with pytest.raises(FileNotFoundError):
        ws.ensure_subdirs()
    ws.data_dir.mkdir()
    ws.ensure_subdirs()
    ws.ensure_subdirs()  # idempotent
    for sub in ("corpus", "cache/chunks", "eval/runs", "sessions"):
        assert (ws.data_dir / sub).is_dir()
    assert not ws.config_path.exists()


def test_groq_chat_model_disables_reasoning(monkeypatch):
    from research_agent.config import ModelRef
    from research_agent.models import ModelError, chat_model

    config = Config()
    config.models.judge = ModelRef(provider="groq", model="qwen/qwen3.8-27b", reasoning=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(ModelError, match="GROQ_API_KEY"):
        chat_model(config, "judge")
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    llm = chat_model(config, "judge")
    assert llm.model_name == "qwen/qwen3.8-27b"
    assert llm.reasoning_effort == "none"
    config.models.judge = ModelRef(provider="groq", model="openai/gpt-oss-120b", reasoning=False)
    assert chat_model(config, "judge").reasoning_effort == "low"


def test_bedrock_chat_model_uses_config_region():
    from research_agent.config import ModelRef
    from research_agent.models import chat_model

    config = Config()
    config.bedrock.region = "us-west-2"
    config.models.answer = ModelRef(provider="bedrock", model="some.model-v1:0", max_tokens=512)
    llm = chat_model(config, "answer")
    assert llm.model_id == "some.model-v1:0"
    assert llm.region_name == "us-west-2"
    assert llm.max_tokens == 512
