import pytest
from conftest import MODELS_YAML, make_config

from research_agent.core.config import ConfigError, ModelRef, load_config
from research_agent.core.models import ModelError, chat_model
from research_agent.core.workspace import REPO_ROOT, Workspace


def test_missing_file_is_an_error(tmp_path):
    with pytest.raises(ConfigError, match="nope.yaml not found.*git checkout"):
        load_config(tmp_path / "nope.yaml")


def test_committed_config_is_valid():
    config = load_config(REPO_ROOT / "config.yaml")
    assert config.models.embeddings.provider == "ollama"


def test_models_have_no_defaults_but_other_sections_do(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("models:\n  judge: {provider: anthropic, model: some-model}\n")
    with pytest.raises(ConfigError, match="answer"):
        load_config(path)
    path.write_text(MODELS_YAML)
    config = load_config(path)
    assert config.models.answer.model == "gemma4:12b-mlx" and config.models.reranker is None
    assert config.chunking.target_tokens == 400


@pytest.mark.parametrize(
    "text",
    [
        "models:\n  judge: {provider: ollama}\n",  # no model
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
    for sub in ("corpus", "cache/chunks", "eval/runs"):
        assert (ws.data_dir / sub).is_dir()
    assert not ws.config_path.exists()


def test_chat_model_passes_params_to_the_provider():
    config = make_config()
    config.models.answer = ModelRef(
        provider="bedrock_converse",
        model="some.model-v1:0",
        params={"region_name": "us-west-2", "max_tokens": 512},
    )
    llm = chat_model(config, "answer")
    assert type(llm).__name__ == "ChatBedrockConverse"
    assert (llm.model_id, llm.region_name, llm.max_tokens) == ("some.model-v1:0", "us-west-2", 512)
    assert llm.temperature is None  # not sent unless params set it
    # The default extractor is Ollama, whose cap is num_predict.
    extractor = chat_model(config, "extractor")
    assert (extractor.num_predict, extractor.reasoning) == (2048, False)
    config.models.judge = ModelRef(provider="bogus", model="x")
    with pytest.raises(ModelError, match="bogus/x"):
        chat_model(config, "judge")
