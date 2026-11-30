"""FastAPI service for the web UI. Local, single-user, bound to 127.0.0.1 by `serve`.

Read-only for the corpus and Neo4j: ingest runs from the CLI. The only writes are the
chat history (data/chat.json).

There is no login: only local processes can connect. TrustedHostMiddleware rejects a
Host that is not loopback, which blocks DNS rebinding from a web page in the browser.
"""

from __future__ import annotations

import asyncio
import json
import re
import threading
from collections.abc import Callable
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass, field
from typing import Annotated

from botocore.exceptions import BotoCoreError, ClientError
from fastapi import Body, FastAPI, HTTPException, Query
from starlette.middleware.trustedhost import TrustedHostMiddleware

from ..chat.agent import SyncAgent, make_research
from ..chat.history import ChatHistory
from ..core.checks import run_checks
from ..core.config import Config
from ..core.db import StoreError
from ..core.models import ModelError, chat_model, model_id
from ..core.workspace import Workspace
from ..ingest.run import paper_statuses
from ..retrieval.corpus import Corpus, find_entity, get_neighborhood, get_passage, open_corpus

# Bedrock errors, such as an expired AWS token.
PROVIDER_ERRORS = (BotoCoreError, ClientError)

# serve binds IPv4 only; TrustedHostMiddleware cannot parse a bracketed IPv6 Host.
LOCAL_HOSTS = ["127.0.0.1", "localhost"]
RUN_ID = re.compile(r"^\d{8}T\d{6}Z(-\d+)?$")


@dataclass
class Services:
    """What the routes need. Built lazily from config; tests pass fakes."""

    ws: Workspace
    config: Config
    # Store, embedder, and search, shared by every route and the chat agent.
    corpus: Corpus | None = None
    # The chat agent (chat.agent.SyncAgent): anything with ask(message, history).
    agent: object | None = None
    checks: Callable[[Config], list] = run_checks
    history: ChatHistory = field(init=False)
    # The agent runs on its own event loop, one turn at a time.
    agent_lock: threading.Lock = field(default_factory=threading.Lock)

    def __post_init__(self) -> None:
        # The chat history all clients share, data/chat.json.
        self.history = ChatHistory(self.ws.chat_path)

    def get_corpus(self) -> Corpus:
        if self.corpus is None:
            self.corpus = open_corpus(self.config)
        return self.corpus

    def get_agent(self):
        """The chat agent, with the MCP server in this process."""
        if self.agent is None:
            corpus = self.get_corpus()
            self.agent = SyncAgent(
                chat_model(self.config, "agent"),
                model_id(self.config.models.agent),
                corpus,
                make_research(self.config, corpus),
            )
        return self.agent


def create_app(services: Services) -> FastAPI:
    s = services

    @asynccontextmanager
    async def lifespan(_app):
        yield
        close = getattr(s.agent, "close", None)
        if close is not None:
            # SyncAgent runs its own event loop, which cannot run inside this one.
            await asyncio.to_thread(close)

    app = FastAPI(title="research_agent", version="0.1", lifespan=lifespan)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=LOCAL_HOSTS)

    def corpus() -> Corpus:
        try:
            return s.get_corpus()
        except (StoreError, ModelError) as e:
            raise HTTPException(503, str(e)) from e

    @app.get("/health")
    def health() -> dict:
        checks = s.checks(s.config)
        return {
            "ok": all(c.status != "fail" for c in checks),
            "checks": [asdict(c) for c in checks],
        }

    @app.get("/status")
    def status() -> dict:
        papers = [asdict(p) for p in paper_statuses(s.ws, s.config)]
        return {"papers": papers, "graph": corpus().store.graph_counts()}

    @app.get("/chat")
    def chat_history() -> dict:
        """The shared chat history (data/chat.json), oldest turn first."""
        return {"turns": s.history.turns()}

    @app.post("/chat")
    def chat(message: Annotated[str, Body(embed=True, min_length=1, max_length=2000)]) -> dict:
        """One chat turn with the chat agent, appended to the shared history."""
        try:
            with s.agent_lock:
                result = s.get_agent().ask(message, s.history.pairs())
                turn = s.history.append(message, result)
        except (StoreError, ModelError, *PROVIDER_ERRORS) as e:
            raise HTTPException(503, f"{type(e).__name__}: {e}") from e
        return turn

    @app.post("/chat/archive")
    def chat_archive() -> dict:
        """Move the history to data/chat_archive_<time>.json; the chat starts empty."""
        with s.agent_lock:
            path = s.history.archive()
        return {"archived": s.ws.rel(path) if path else None}

    @app.get("/entities/search")
    def entity_search(q: str = Query(min_length=1, max_length=200)) -> dict:
        return find_entity(corpus(), q)

    @app.get("/entities/{entity_id}/neighborhood")
    def entity_neighborhood(
        entity_id: str, label: str = Query(...), hops: int = Query(1, ge=1, le=3)
    ) -> dict:
        try:
            return get_neighborhood(corpus(), entity_id, label, hops)
        except ValueError as e:
            raise HTTPException(404, str(e)) from e

    @app.get("/chunks/{chunk_id}")
    def chunk(chunk_id: str) -> dict:
        """The passage, as the MCP get_passage tool returns it."""
        try:
            return get_passage(corpus(), chunk_id)
        except ValueError as e:
            raise HTTPException(404, str(e)) from e

    runs_dir = s.ws.data_dir / "eval" / "runs"

    @app.get("/eval/runs")
    def eval_runs() -> list[dict]:
        out = []
        for d in sorted(runs_dir.glob("*/summary.json"), reverse=True):
            meta = json.loads(d.read_text()).get("meta", {})
            out.append(
                {
                    "id": d.parent.name,
                    "started_at": meta.get("started_at"),
                    "questions": meta.get("questions"),
                    "strategies": meta.get("strategies", []),
                    "models": meta.get("models", {}),
                }
            )
        return out

    @app.get("/eval/runs/{run_id}")
    def eval_run(run_id: str) -> dict:
        if not RUN_ID.match(run_id) or not (runs_dir / run_id / "summary.json").exists():
            raise HTTPException(404, "no such run")
        d = runs_dir / run_id
        summary = json.loads((d / "summary.json").read_text())
        results_path = d / "results.jsonl"
        results = (
            [json.loads(line) for line in results_path.read_text().splitlines() if line.strip()]
            if results_path.exists()
            else []
        )
        report = d / "report.md"
        return {
            "id": run_id,
            "meta": summary.get("meta", {}),
            "summary": summary.get("summary", {}),
            "extraction": summary.get("extraction"),
            "warnings": summary.get("warnings", []),
            "results": results,
            "report_md": report.read_text() if report.exists() else "",
        }

    return app
