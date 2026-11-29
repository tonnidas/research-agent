import httpx
import pytest
from neo4j.exceptions import AuthError, ServiceUnavailable

from research_agent.config import Config, ModelRef
from research_agent.db import EmbeddingMeta, StoreError
from research_agent.doctor import (
    check_embedding_index,
    check_models,
    check_neo4j,
    check_ollama,
)


class FakeDriver:
    def __init__(self, version="5.26.0", error=None):
        self.version = version
        self.error = error

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def verify_connectivity(self):
        if self.error:
            raise self.error

    def execute_query(self, query, database_=None):
        return [{"version": self.version, "edition": "community"}], None, None


def factory(driver):
    return lambda uri, auth, connection_timeout: driver


@pytest.fixture
def password(monkeypatch):
    monkeypatch.setenv("NEO4J_PASSWORD", "secret-pass")


def test_neo4j_missing_password(monkeypatch):
    monkeypatch.delenv("NEO4J_PASSWORD", raising=False)
    result = check_neo4j(Config(), driver_factory=factory(FakeDriver()))
    assert result.status == "fail"
    assert ".env" in result.fix


def test_neo4j_ok(password):
    result = check_neo4j(Config(), driver_factory=factory(FakeDriver("5.26.0")))
    assert result.status == "ok"
    assert "5.26.0" in result.detail


def test_neo4j_too_old(password):
    result = check_neo4j(Config(), driver_factory=factory(FakeDriver("5.10.0")))
    assert result.status == "fail"
    assert "older" in result.detail


@pytest.mark.parametrize(
    ("error", "hint"),
    [
        (AuthError("bad credentials"), "password"),
        (ServiceUnavailable("down"), "docker compose up -d"),
    ],
)
def test_neo4j_errors(password, error, hint):
    result = check_neo4j(Config(), driver_factory=factory(FakeDriver(error=error)))
    assert result.status == "fail"
    assert hint in result.fix


def ollama_client(models=None, fail=False):
    def handler(request):
        if fail:
            raise httpx.ConnectError("refused", request=request)
        return httpx.Response(200, json={"models": [{"name": m} for m in models or []]})

    return httpx.Client(transport=httpx.MockTransport(handler))


def test_ollama_all_models_pulled():
    client = ollama_client(["gemma4:12b-mlx", "nomic-embed-text:latest"])
    results = check_ollama(Config(), client=client)
    assert [r.status for r in results] == ["ok", "ok", "ok"]


def test_ollama_missing_model():
    results = check_ollama(Config(), client=ollama_client(["gemma4:12b-mlx"]))
    missing = [r for r in results if r.status == "fail"]
    assert len(missing) == 1
    assert missing[0].fix == "ollama pull nomic-embed-text"


def test_ollama_unreachable():
    results = check_ollama(Config(), client=ollama_client(fail=True))
    assert len(results) == 1
    assert results[0].status == "fail"
    assert "ollama serve" in results[0].fix


def test_models_check_builds_each_client():
    config = Config()
    assert [r.status for r in check_models(config)] == ["ok"]
    config.models.judge = ModelRef(provider="bogus", model="x")
    results = check_models(config)
    assert [r.name for r in results] == ["Model judge"]
    assert results[0].status == "fail" and "bogus/x" in results[0].detail


def test_embedding_index_states(fake_store):
    config = Config()
    assert check_embedding_index(config, lambda c: fake_store).status == "skip"
    fake_store.meta = EmbeddingMeta("ollama/nomic-embed-text", 768)
    result = check_embedding_index(config, lambda c: fake_store)
    assert result.status == "ok" and "768" in result.detail
    fake_store.meta = EmbeddingMeta("ollama/other", 1024)
    result = check_embedding_index(config, lambda c: fake_store)
    assert result.status == "fail"
    assert "init --stage embed" in result.fix


def test_embedding_index_without_neo4j():
    def broken(config):
        raise StoreError("down")

    assert check_embedding_index(Config(), broken).status == "skip"
