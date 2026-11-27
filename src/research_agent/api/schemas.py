"""Request and response bodies. AskResponse has the same fields as `ask --json`."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Strategy = Literal["vector", "graph", "hybrid", "agent_pipeline"]


class HistoryTurn(BaseModel):
    question: str = Field(max_length=2000)
    answer: str = Field("", max_length=20000, description="Empty when the turn was refused.")


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    strategy: Strategy = "agent_pipeline"
    history: list[HistoryTurn] = Field(default_factory=list, max_length=20)


class CitationOut(BaseModel):
    number: int
    chunk_id: str
    paper_id: str
    paper_title: str
    section_title: str
    pages: str
    text: str


class ChunkOut(BaseModel):
    id: str
    text: str
    paper_id: str
    paper_title: str
    section_title: str
    section_kind: str
    page_start: int
    page_end: int
    score: float = 0.0


class AskResponse(BaseModel):
    question: str
    standalone: str
    strategy: str
    answer: str
    refused: bool
    citations: list[CitationOut]
    retrieved: list[ChunkOut]
    warnings: list[str]
    trace: dict
    graph_paths: list[str]


class CheckOut(BaseModel):
    name: str
    status: Literal["ok", "fail", "skip"]
    detail: str
    fix: str = ""


class HealthOut(BaseModel):
    ok: bool
    checks: list[CheckOut]


class PaperOut(BaseModel):
    key: str
    paper_id: str | None
    title: str
    pages: int | None
    sections: int | None
    chunks: int | None
    state: str
    detail: str = ""


class StatusOut(BaseModel):
    papers: list[PaperOut]
    graph: dict[str, int]


class DocumentOut(BaseModel):
    file: str
    bytes: int
    replaced: bool


class JobOut(BaseModel):
    id: str
    kind: Literal["sync"]
    state: Literal["queued", "running", "done", "failed"]
    created_at: str
    finished_at: str | None = None
    current: str | None = Field(None, description="File being built.")
    files_done: int = 0
    report: dict | None = None
    error: str | None = None


class EntityOut(BaseModel):
    label: str
    id: str
    name: str
    aliases: list[str] = Field(default_factory=list)


class EntitySearchOut(BaseModel):
    match: EntityOut | None
    others: list[EntityOut]


class NodeOut(BaseModel):
    label: str
    id: str
    name: str


class EdgeOut(BaseModel):
    type: str
    start: str
    end: str
    chunk_ids: list[str]
    evidence: str = ""


class NeighborhoodOut(BaseModel):
    center: NodeOut
    nodes: list[NodeOut]
    edges: list[EdgeOut]


class EvalRunSummary(BaseModel):
    id: str
    started_at: str | None
    questions: int | None
    strategies: list[str]
    models: dict[str, str]


class EvalRunOut(BaseModel):
    id: str
    meta: dict
    summary: dict
    extraction: dict | None
    warnings: list[str]
    results: list[dict]
    report_md: str
