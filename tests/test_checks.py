from types import SimpleNamespace

import httpx
import pytest
from conftest import make_config
from neo4j.exceptions import AuthError, ServiceUnavailable

import research_agent.core.checks as checks
from research_agent.core.checks import (
    check_embedding_index,
    check_models,
    check_neo4j,
    check_ollama,
)
from research_agent.core.config import ModelRef
from research_agent.core.db import EmbeddingMeta, StoreError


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


def use_driver(monkeypatch, driver):
    fake = SimpleNamespace(driver=lambda uri, auth, connection_timeout: driver)
    monkeypatch.setattr(checks, "GraphDatabase", fake)


@pytest.fixture
def password(monkeypatch):
    monkeypatch.setenv("NEO4J_PASSWORD", "secret-pass")


def test_neo4j_missing_password(monkeypatch):
    monkeypatch.delenv("NEO4J_PASSWORD", raising=False)
    use_driver(monkeypatch, FakeDriver())
    result = check_neo4j(make_config())
    assert result.status == "fail"
    assert ".env" in result.fix


def test_neo4j_ok(password, monkeypatch):
    use_driver(monkeypatch, FakeDriver("5.26.0"))
    result = check_neo4j(make_config())
    assert result.status == "ok"
    assert "5.26.0" in result.detail


def test_neo4j_too_old(password, monkeypatch):
    use_driver(monkeypatch, FakeDriver("5.10.0"))
    result = check_neo4j(make_config())
    assert result.status == "fail"
    assert "older" in result.detail


@pytest.mark.parametrize(
    ("error", "hint"),
    [
        (AuthError("bad credentials"), "password"),
        (ServiceUnavailable("down"), "docker compose up -d"),
    ],
)
def test_neo4j_errors(password, monkeypatch, error, hint):
    use_driver(monkeypatch, FakeDriver(error=error))
    result = check_neo4j(make_config())
    assert result.status == "fail"
    assert hint in result.fix


def use_ollama(monkeypatch, models=None, fail=False):
    def get(url, timeout):
        request = httpx.Request("GET", url)
        if fail:
            raise httpx.ConnectError("refused", request=request)
        body = {"models": [{"name": m} for m in models or []]}
        return httpx.Response(200, json=body, request=request)

    monkeypatch.setattr(checks.httpx, "get", get)


def test_ollama_all_models_pulled(monkeypatch):
    use_ollama(monkeypatch, ["gemma4:12b-mlx", "nomic-embed-text:latest"])
    results = check_ollama(make_config())
    assert [r.status for r in results] == ["ok", "ok", "ok"]


def test_ollama_missing_model(monkeypatch):
    use_ollama(monkeypatch, ["gemma4:12b-mlx"])
    results = check_ollama(make_config())
    missing = [r for r in results if r.status == "fail"]
    assert len(missing) == 1
    assert missing[0].fix == "ollama pull nomic-embed-text"


def test_ollama_unreachable(monkeypatch):
    use_ollama(monkeypatch, fail=True)
    results = check_ollama(make_config())
    assert len(results) == 1
    assert results[0].status == "fail"
    assert "ollama serve" in results[0].fix


def test_models_check_builds_each_client():
    config = make_config()
    assert [r.status for r in check_models(config)] == ["ok"]
    config.models.judge = ModelRef(provider="bogus", model="x")
    results = check_models(config)
    assert [r.name for r in results] == ["Model judge"]
    assert results[0].status == "fail" and "bogus/x" in results[0].detail


def test_embedding_index_states(fake_store, monkeypatch):
    monkeypatch.setattr(checks.GraphStore, "connect", classmethod(lambda cls, c: fake_store))
    config = make_config()
    assert check_embedding_index(config).status == "skip"
    fake_store.meta = EmbeddingMeta("ollama/nomic-embed-text", 768)
    result = check_embedding_index(config)
    assert result.status == "ok" and "768" in result.detail
    fake_store.meta = EmbeddingMeta("ollama/other", 1024)
    result = check_embedding_index(config)
    assert result.status == "fail"
    assert "ingest --rebuild" in result.fix


def test_embedding_index_without_neo4j(monkeypatch):
    def broken(cls, config):
        raise StoreError("down")

    monkeypatch.setattr(checks.GraphStore, "connect", classmethod(broken))
    assert check_embedding_index(make_config()).status == "skip"
