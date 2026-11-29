"""FastAPI service over the core package. Local, single-user, bound to 127.0.0.1 by `serve`.

There is no login: only local processes can connect. LocalOnly still rejects requests
whose Host or Origin is not local, so a web page open in the user's browser cannot
drive the API (DNS rebinding, cross-site form posts).
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import threading
from collections.abc import Callable
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Annotated
from urllib.parse import urlsplit

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from ..chat import ChatHistory
from ..config import Config
from ..db import GraphStore, StoreError
from ..doctor import run_checks
from ..explore import find_entity, neighborhood
from ..models import ModelError, chat_model, model_id
from ..pipeline.run import BuildError, paper_statuses
from ..pipeline.run import sync as run_sync
from ..workspace import Workspace
from .jobs import JobBusy, Jobs
from .schemas import (
    ArchiveOut,
    ChatHistoryOut,
    ChatRequest,
    ChatTurnOut,
    CheckOut,
    DocumentOut,
    EntityOut,
    EntitySearchOut,
    EvalRunOut,
    EvalRunSummary,
    HealthOut,
    JobOut,
    NeighborhoodOut,
    PaperOut,
    StatusOut,
)

try:  # Bedrock errors, such as an expired AWS token
    from botocore.exceptions import BotoCoreError, ClientError

    PROVIDER_ERRORS: tuple[type[Exception], ...] = (BotoCoreError, ClientError)
except ImportError:
    PROVIDER_ERRORS = ()

LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}
MAX_UPLOAD_BYTES = 100 * 1024 * 1024
PDF_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,150}\.pdf$")
RUN_ID = re.compile(r"^\d{8}T\d{6}Z(-\d+)?$")


class LocalOnly:
    """403 unless Host is a loopback name and any Origin is a loopback origin."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    @staticmethod
    def _host(value: str) -> str:
        # "127.0.0.1:8000" -> "127.0.0.1"; "[::1]:8000" -> "::1"
        return urlsplit(f"//{value}").hostname or ""

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http":
            headers = {k.decode().lower(): v.decode() for k, v in scope["headers"]}
            host_ok = self._host(headers.get("host", "")) in LOCAL_HOSTS
            origin = headers.get("origin")
            origin_ok = origin is None or (urlsplit(origin).hostname or "") in LOCAL_HOSTS
            if not (host_ok and origin_ok):
                response = JSONResponse({"detail": "local requests only"}, status_code=403)
                await response(scope, receive, send)
                return
        await self.app(scope, receive, send)


@dataclass
class Services:
    """What the routes need. Built lazily from config; tests pass fakes."""

    ws: Workspace
    config: Config
    store: GraphStore | None = None
    # The chat agent (agent_tools.SyncAgent): anything with ask(message, history).
    agent: object | None = None
    # The shared chat history; None means data/chat.json.
    history: ChatHistory | None = None
    checks: Callable[[Config], list] = run_checks
    sync: Callable[..., object] = run_sync
    jobs: Jobs = field(default_factory=Jobs)
    # The agent runs on its own event loop, one turn at a time.
    agent_lock: threading.Lock = field(default_factory=threading.Lock)

    def __post_init__(self) -> None:
        if self.history is None:
            self.history = ChatHistory(self.ws.chat_path)

    def get_store(self) -> GraphStore:
        if self.store is None:
            self.store = GraphStore.connect(self.config)
        return self.store

    def get_agent(self):
        """agent_tools with the MCP server in this process."""
        if self.agent is None:
            from ..agent_tools import SyncAgent, make_research
            from ..models import embedder
            from ..retrieval.search import Search

            research = make_research(
                self.config,
                self.get_store(),
                embedder(self.config),
                Search.from_config(self.config),
            )
            self.agent = SyncAgent(
                self.config,
                chat_model(self.config, "agent"),
                model_id(self.config.models.agent),
                transport="memory",
                research=research,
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
    app.add_middleware(LocalOnly)

    def store() -> GraphStore:
        try:
            return s.get_store()
        except StoreError as e:
            raise HTTPException(503, str(e)) from e

    @app.get("/health", response_model=HealthOut)
    def health() -> HealthOut:
        checks = [CheckOut(**asdict(c)) for c in s.checks(s.config)]
        return HealthOut(ok=all(c.status != "fail" for c in checks), checks=checks)

    @app.get("/status", response_model=StatusOut)
    def status() -> StatusOut:
        papers = [PaperOut(**asdict(p)) for p in paper_statuses(s.ws, s.config)]
        return StatusOut(papers=papers, graph=store().graph_counts())

    @app.post("/documents", response_model=DocumentOut, status_code=201)
    async def upload(file: Annotated[UploadFile, File()], replace: bool = False) -> DocumentOut:
        name = Path(file.filename or "").name
        if not PDF_NAME.match(name):
            raise HTTPException(
                422, "file name must be letters, digits, '.', '_', '-' and end in .pdf"
            )
        data = await file.read(MAX_UPLOAD_BYTES + 1)
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, f"file is larger than {MAX_UPLOAD_BYTES // 2**20} MB")
        if not data.startswith(b"%PDF"):
            raise HTTPException(422, "not a PDF")
        s.ws.corpus_dir.mkdir(parents=True, exist_ok=True)
        target = s.ws.corpus_dir / name
        existed = target.exists()
        if existed and not replace:
            raise HTTPException(409, f"{name} already exists; pass replace=true to overwrite")
        tmp = target.with_name(f".{name}.upload")
        tmp.write_bytes(data)
        os.replace(tmp, target)
        return DocumentOut(file=s.ws.rel(target), bytes=len(data), replaced=existed)

    @app.post("/sync", response_model=JobOut, status_code=202)
    def sync() -> JobOut:
        def run(on_file):
            return s.sync(s.ws, s.config, on_file=on_file)

        try:
            return s.jobs.start_sync(run)
        except JobBusy as e:
            raise HTTPException(409, str(e)) from e

    @app.get("/jobs/{job_id}", response_model=JobOut)
    def job(job_id: str) -> JobOut:
        found = s.jobs.get(job_id)
        if found is None:
            raise HTTPException(404, "no such job")
        return found

    @app.get("/chat", response_model=ChatHistoryOut)
    def chat_history() -> ChatHistoryOut:
        """The shared chat history (data/chat.json), oldest turn first."""
        return ChatHistoryOut(turns=s.history.turns())

    @app.post("/chat", response_model=ChatTurnOut)
    def chat(body: ChatRequest) -> ChatTurnOut:
        """One chat turn with agent_tools, appended to the shared history."""
        try:
            with s.agent_lock:
                result = s.get_agent().ask(body.message, s.history.pairs())
                turn = s.history.append(body.message, result)
        except (StoreError, ModelError, *PROVIDER_ERRORS) as e:
            raise HTTPException(503, f"{type(e).__name__}: {e}") from e
        return ChatTurnOut(**turn)

    @app.post("/chat/archive", response_model=ArchiveOut)
    def chat_archive() -> ArchiveOut:
        """Move the history to data/chat_archive_<time>.json; the chat starts empty."""
        with s.agent_lock:
            path = s.history.archive()
        return ArchiveOut(archived=s.ws.rel(path) if path else None)

    @app.get("/entities/search", response_model=EntitySearchOut)
    def entity_search(q: str = Query(min_length=1, max_length=200)) -> EntitySearchOut:
        match, others = find_entity(store().entity_catalog(), q)

        def out(r):
            return EntityOut(
                label=r["label"], id=r["id"], name=r["name"], aliases=r.get("aliases") or []
            )

        return EntitySearchOut(match=out(match) if match else None, others=[out(r) for r in others])

    @app.get("/entities/{entity_id}/neighborhood", response_model=NeighborhoodOut)
    def entity_neighborhood(
        entity_id: str, label: str = Query(...), hops: int = Query(1, ge=1, le=3)
    ) -> NeighborhoodOut:
        st = store()
        entity = next(
            (r for r in st.entity_catalog() if r["label"] == label and r["id"] == entity_id),
            None,
        )
        if entity is None:
            raise HTTPException(404, f"no {label} with id {entity_id}")
        nb = neighborhood(st, entity, hops)
        return NeighborhoodOut(
            center=nb.center,
            nodes=list(nb.nodes.values()),
            edges=[asdict(e) for e in nb.edges],
        )

    @app.get("/chunks/{chunk_id}")
    def chunk(chunk_id: str) -> dict:
        hits = store().chunks_by_ids([chunk_id])
        if not hits:
            raise HTTPException(404, "no such chunk")
        return asdict(hits[0])

    runs_dir = s.ws.data_dir / "eval" / "runs"

    @app.get("/eval/runs", response_model=list[EvalRunSummary])
    def eval_runs() -> list[EvalRunSummary]:
        out = []
        for d in sorted(runs_dir.glob("*/summary.json"), reverse=True):
            meta = json.loads(d.read_text()).get("meta", {})
            out.append(
                EvalRunSummary(
                    id=d.parent.name,
                    started_at=meta.get("started_at"),
                    questions=meta.get("questions"),
                    strategies=meta.get("strategies", []),
                    models=meta.get("models", {}),
                )
            )
        return out

    @app.get("/eval/runs/{run_id}", response_model=EvalRunOut)
    def eval_run(run_id: str) -> EvalRunOut:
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
        return EvalRunOut(
            id=run_id,
            meta=summary.get("meta", {}),
            summary=summary.get("summary", {}),
            extraction=summary.get("extraction"),
            warnings=summary.get("warnings", []),
            results=results,
            report_md=report.read_text() if report.exists() else "",
        )

    @app.exception_handler(BuildError)
    async def build_error(_, exc: BuildError):
        return JSONResponse({"detail": str(exc)}, status_code=500)

    return app
