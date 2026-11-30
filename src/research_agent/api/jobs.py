"""Background ingest jobs. One runs at a time: two builds would race on the manifest."""

from __future__ import annotations

import threading
import uuid
from collections.abc import Callable
from dataclasses import asdict
from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, Field


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class JobOut(BaseModel):
    id: str
    kind: Literal["ingest"]
    state: Literal["queued", "running", "done", "failed"]
    created_at: str
    finished_at: str | None = None
    current: str | None = Field(None, description="File being built.")
    files_done: int = 0
    report: dict | None = None
    error: str | None = None


class JobBusy(Exception):
    """An ingest is already queued or running."""


class Jobs:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[str, JobOut] = {}

    def get(self, job_id: str) -> JobOut | None:
        with self._lock:
            job = self._jobs.get(job_id)
            return job.model_copy() if job else None

    def start_ingest(self, run: Callable[[Callable[[str], None]], object]) -> JobOut:
        """Start run(on_file) in a thread; it returns a BuildReport."""
        with self._lock:
            if any(j.state in ("queued", "running") for j in self._jobs.values()):
                raise JobBusy("an ingest is already running")
            job = JobOut(id=uuid.uuid4().hex[:12], kind="ingest", state="queued", created_at=_now())
            self._jobs[job.id] = job

        def on_file(key: str) -> None:
            with self._lock:
                if job.current is not None:
                    job.files_done += 1
                job.current = key

        def work() -> None:
            with self._lock:
                job.state = "running"
            try:
                report = run(on_file)
            except Exception as e:  # reported to the client through GET /jobs/{id}
                with self._lock:
                    job.state, job.error = "failed", f"{type(e).__name__}: {e}"
                    job.finished_at = _now()
                return
            with self._lock:
                job.report = asdict(report)
                job.state = "failed" if report.failed else "done"
                job.current = None
                job.files_done = report.files
                job.finished_at = _now()

        threading.Thread(target=work, name=f"ingest-{job.id}", daemon=True).start()
        return job.model_copy()
