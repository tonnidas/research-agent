"""The chat request body, and the ingest job state that /ingest and /jobs return."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)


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
