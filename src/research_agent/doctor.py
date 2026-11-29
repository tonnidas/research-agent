"""Preflight checks that every command runs before doing work (and GET /health)."""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import httpx
from neo4j import GraphDatabase
from neo4j.exceptions import AuthError, Neo4jError, ServiceUnavailable

from .config import Config
from .db import GraphStore, StoreError
from .models import model_id

# Native vector indexes arrived in Neo4j 5.11.
MIN_NEO4J_VERSION = (5, 11)
# Where Ollama listens unless a role sets params.base_url.
DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"


@dataclass(frozen=True)
class CheckResult:
    name: str
    status: str  # "ok", "fail", or "skip"
    detail: str
    fix: str = ""

    @property
    def ok(self) -> bool:
        return self.status != "fail"


def check_data(data_dir: Path) -> CheckResult:
    """data/ is git-ignored, so a fresh clone does not have it; the app creates only its
    subfolders."""
    if not data_dir.is_dir():
        return _fail(
            "Data",
            f"{data_dir.name}/ not found",
            f"Create it and add PDFs: mkdir -p {data_dir.name}/corpus",
        )
    return _ok("Data", f"{data_dir.name}/")


def check_config(path: Path, config: Config) -> CheckResult:
    """config.yaml must exist: without it the built-in defaults run silently."""
    if not path.exists():
        return _fail(
            "Config",
            f"{path.name} not found",
            f"Restore it with `git checkout {path.name}`.",
        )
    providers = sorted({ref.provider for ref in config.models.roles().values()})
    return _ok("Config", f"{path.name} ({', '.join(providers)})")


def _ok(name: str, detail: str) -> CheckResult:
    return CheckResult(name, "ok", detail)


def _fail(name: str, detail: str, fix: str) -> CheckResult:
    return CheckResult(name, "fail", detail, fix)


def _parse_version(text: str) -> tuple[int, ...]:
    parts = []
    for piece in text.split("."):
        digits = "".join(ch for ch in piece if ch.isdigit())
        if not digits:
            break
        parts.append(int(digits))
    return tuple(parts)


def check_neo4j(config: Config, driver_factory: Callable = GraphDatabase.driver) -> CheckResult:
    name = "Neo4j"
    settings = config.neo4j
    password = os.environ.get(settings.password_env)
    if not password:
        return _fail(
            name,
            f"{settings.password_env} is not set",
            f"Add {settings.password_env}=... to .env in the repo root.",
        )
    try:
        with driver_factory(
            settings.uri, auth=(settings.user, password), connection_timeout=5
        ) as driver:
            driver.verify_connectivity()
            records, _, _ = driver.execute_query(
                "CALL dbms.components() YIELD versions, edition "
                "RETURN versions[0] AS version, edition",
                database_=settings.database,
            )
    except AuthError:
        return _fail(
            name,
            f"login failed for user '{settings.user}'",
            "The password does not match the one Neo4j was first started with. "
            "Neo4j keeps the first password in data/neo4j; use that one or "
            "clear the folder.",
        )
    except ServiceUnavailable:
        return _fail(
            name,
            f"cannot reach {settings.uri}",
            "Start Neo4j from the repo root: docker compose up -d",
        )
    except Neo4jError as e:
        return _fail(
            name,
            f"query failed: {e}",
            "Check the Neo4j logs from the repo root: docker compose logs neo4j",
        )

    version = records[0]["version"]
    edition = records[0]["edition"]
    if _parse_version(version) < MIN_NEO4J_VERSION:
        need = ".".join(map(str, MIN_NEO4J_VERSION))
        return _fail(
            name,
            f"version {version} is older than {need}",
            "Use the image in docker-compose.yml (neo4j:5.26-community).",
        )
    return _ok(name, f"{version} {edition} at {settings.uri}")


def check_ollama(config: Config, client: httpx.Client | None = None) -> list[CheckResult]:
    needed = sorted(
        {ref.model for ref in config.models.roles().values() if ref.provider == "ollama"}
    )
    if not needed:
        return [CheckResult("Ollama", "skip", "no role uses Ollama")]

    base_url = next(
        (
            ref.params["base_url"]
            for ref in config.models.roles().values()
            if ref.provider == "ollama" and ref.params.get("base_url")
        ),
        DEFAULT_OLLAMA_URL,
    ).rstrip("/")
    owns_client = client is None
    client = client or httpx.Client(timeout=5)
    try:
        response = client.get(f"{base_url}/api/tags")
        response.raise_for_status()
        installed = {m["name"] for m in response.json().get("models", [])}
    except (httpx.HTTPError, ValueError) as e:
        return [
            _fail(
                "Ollama",
                f"cannot reach {base_url} ({type(e).__name__})",
                "Start Ollama: ollama serve, or open the Ollama app.",
            )
        ]
    finally:
        if owns_client:
            client.close()

    results = [_ok("Ollama", f"reachable at {base_url}")]
    for model in needed:
        # Ollama lists untagged models as "<name>:latest".
        found = model in installed or (":" not in model and f"{model}:latest" in installed)
        if found:
            results.append(_ok(f"Model {model}", "pulled"))
        else:
            results.append(_fail(f"Model {model}", "not pulled", f"ollama pull {model}"))
    return results


def check_embedding_index(
    config: Config, store_factory: Callable = GraphStore.connect
) -> CheckResult:
    name = "Embedding index"
    try:
        with store_factory(config) as store:
            meta = store.embedding_meta()
    except StoreError as e:
        return CheckResult(name, "skip", f"Neo4j unavailable ({e})")
    if meta is None:
        return CheckResult(name, "skip", "not built yet; run init")
    configured = model_id(config.models.embeddings)
    if meta.model != configured:
        return _fail(
            name,
            f"built with {meta.model}, config uses {configured}",
            "Re-embed every paper with the configured model: init --stage embed",
        )
    return _ok(name, f"{meta.model}, {meta.dimension} dims")


def check_models(config: Config) -> list[CheckResult]:
    """Build every role's model client (no model call): catches an unknown provider, a
    missing provider package, or a missing API key before any work starts."""
    from .models import chat_model, embedder

    failed = []
    for role, ref in config.models.roles().items():
        try:
            embedder(config) if role == "embeddings" else chat_model(config, role)
        except Exception as e:  # ModelError, or a provider's own error type
            failed.append(
                _fail(
                    f"Model {role}",
                    f"{model_id(ref)}: {type(e).__name__}: {e}",
                    f"Fix models.{role} in config.yaml: a LangChain provider name, its "
                    "package installed (pip install langchain-<provider>), and its API key.",
                )
            )
    return failed or [_ok("Models", ", ".join(config.models.roles()))]


def run_checks(config: Config) -> list[CheckResult]:
    neo4j = check_neo4j(config)
    results = [neo4j]
    results += check_models(config)
    results += check_ollama(config)
    if neo4j.status == "ok":
        results.append(check_embedding_index(config))
    else:
        results.append(CheckResult("Embedding index", "skip", "needs Neo4j"))
    return results
