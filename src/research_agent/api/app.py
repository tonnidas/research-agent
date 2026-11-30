"""FastAPI service over the core package. Local, single-user, bound to 127.0.0.1 by `serve`.

There is no login: only local processes can connect. TrustedHostMiddleware rejects a
Host that is not loopback, which blocks DNS rebinding from a web page in the browser.
Origin is not checked, so a cross-site page can still post to /documents and /ingest
without reading the reply.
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

from fastapi import Body, FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import JSONResponse
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .. import tools
from ..agent_tools import SyncAgent, make_research
from ..chat import ChatHistory
from ..checks import run_checks
from ..config import Config
from ..db import GraphStore, StoreError
from ..ingest.run import BuildError, paper_statuses
from ..ingest.run import ingest as run_ingest
from ..models import ModelError, chat_model, embedder, model_id
from ..retrieval.search import Search
from ..workspace import Workspace
from .jobs import JobBusy, JobOut, Jobs

try:  # Bedrock errors, such as an expired AWS token
    from botocore.exceptions import BotoCoreError, ClientError

    PROVIDER_ERRORS: tuple[type[Exception], ...] = (BotoCoreError, ClientError)
except ImportError:
    PROVIDER_ERRORS = ()

# serve binds IPv4 only; TrustedHostMiddleware cannot parse a bracketed IPv6 Host.
LOCAL_HOSTS = ["127.0.0.1", "localhost"]
MAX_UPLOAD_BYTES = 100 * 1024 * 1024
PDF_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,150}\.pdf$")
RUN_ID = re.compile(r"^\d{8}T\d{6}Z(-\d+)?$")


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
    ingest: Callable[..., object] = run_ingest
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
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=LOCAL_HOSTS)

    def store() -> GraphStore:
        try:
            return s.get_store()
        except StoreError as e:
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
        return {"papers": papers, "graph": store().graph_counts()}

    @app.post("/documents", status_code=201)
    async def upload(file: Annotated[UploadFile, File()], replace: bool = False) -> dict:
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
        return {"file": s.ws.rel(target), "bytes": len(data), "replaced": existed}

    @app.post("/ingest", status_code=202)
    def ingest() -> JobOut:
        def run(on_file):
            return s.ingest(s.ws, s.config, on_file=on_file)

        try:
            return s.jobs.start_ingest(run)
        except JobBusy as e:
            raise HTTPException(409, str(e)) from e

    @app.get("/jobs/{job_id}")
    def job(job_id: str) -> JobOut:
        found = s.jobs.get(job_id)
        if found is None:
            raise HTTPException(404, "no such job")
        return found

    @app.get("/chat")
    def chat_history() -> dict:
        """The shared chat history (data/chat.json), oldest turn first."""
        return {"turns": s.history.turns()}

    @app.post("/chat")
    def chat(message: Annotated[str, Body(embed=True, min_length=1, max_length=2000)]) -> dict:
        """One chat turn with agent_tools, appended to the shared history."""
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

    def corpus() -> tools.Corpus:
        # The lookup tools read only the store; search and embeddings are not needed.
        return tools.Corpus(store(), None, None)

    @app.get("/entities/search")
    def entity_search(q: str = Query(min_length=1, max_length=200)) -> dict:
        return tools.find_entity(corpus(), q)

    @app.get("/entities/{entity_id}/neighborhood")
    def entity_neighborhood(
        entity_id: str, label: str = Query(...), hops: int = Query(1, ge=1, le=3)
    ) -> dict:
        try:
            return tools.get_neighborhood(corpus(), entity_id, label, hops)
        except ValueError as e:
            raise HTTPException(404, str(e)) from e

    @app.get("/chunks/{chunk_id}")
    def chunk(chunk_id: str) -> dict:
        """The passage, as the MCP get_passage tool returns it."""
        try:
            return tools.get_passage(corpus(), chunk_id)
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

    @app.exception_handler(BuildError)
    async def build_error(_, exc: BuildError):
        return JSONResponse({"detail": str(exc)}, status_code=500)

    return app
