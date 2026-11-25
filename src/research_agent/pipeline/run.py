"""Runs the build stages per paper, skipping work whose inputs have not changed."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from ..config import Config
from ..workspace import Manifest, Workspace, cache_name, file_sha256, write_json_atomic
from .chunk import CHUNKER_VERSION, chunk_paper
from .parse import PARSER_VERSION, ParsedPaper, parse_pdf

STAGES = ("parse", "chunk")


@dataclass
class BuildReport:
    ran: dict[str, int] = field(default_factory=lambda: dict.fromkeys(STAGES, 0))
    skipped: dict[str, int] = field(default_factory=lambda: dict.fromkeys(STAGES, 0))
    failed: list[tuple[str, str]] = field(default_factory=list)
    files: int = 0


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _fingerprints(sha256: str, config: Config) -> dict[str, str]:
    parse_fp = f"{sha256}|parser={PARSER_VERSION}"
    c = config.chunking
    chunk_fp = (
        f"{parse_fp}|chunker={CHUNKER_VERSION}|target={c.target_tokens}|overlap={c.overlap_tokens}"
    )
    return {"parse": parse_fp, "chunk": chunk_fp}


def _is_done(entry: dict, stage: str, fingerprint: str, cache: Path) -> bool:
    record = entry["stages"].get(stage)
    return bool(record) and record["fingerprint"] == fingerprint and cache.exists()


def build(
    ws: Workspace,
    config: Config,
    *,
    rebuild: bool = False,
    stage: str | None = None,
    limit: int | None = None,
    on_file: Callable[[str], None] | None = None,
) -> BuildReport:
    if stage is not None and stage not in STAGES:
        raise ValueError(f"unknown stage '{stage}'; choose from: {', '.join(STAGES)}")
    if rebuild:
        ws.clear_build_cache()
    ws.create()
    # Forcing a stage also reruns every stage after it.
    forced = set(STAGES[STAGES.index(stage) :]) if stage else set()

    manifest = Manifest.load(ws.manifest_path)
    files = ws.corpus_files()
    if limit is not None:
        files = files[:limit]
    report = BuildReport(files=len(files))
    present = {ws.rel(p) for p in ws.corpus_files()}

    for path in files:
        key = ws.rel(path)
        if on_file:
            on_file(key)
        current_stage = "parse"
        try:
            sha = file_sha256(path)
            entry = manifest.entry(key, sha)
            fps = _fingerprints(sha, config)
            parsed: ParsedPaper | None = None

            parsed_path = ws.parsed_dir / cache_name(entry["paper_id"] or "none")
            if "parse" in forced or not _is_done(entry, "parse", fps["parse"], parsed_path):
                parsed = parse_pdf(path, sha, key)
                _check_unique_id(manifest, key, parsed.paper_id, present)
                entry["paper_id"] = parsed.paper_id
                parsed_path = ws.parsed_dir / cache_name(parsed.paper_id)
                write_json_atomic(parsed_path, parsed.to_dict())
                entry["stages"]["parse"] = {"fingerprint": fps["parse"], "completed_at": _now()}
                entry["stats"].update(
                    title=parsed.title,
                    pages=parsed.num_pages,
                    sections=len(parsed.sections),
                    used_page_fallback=parsed.used_page_fallback,
                )
                manifest.save()
                report.ran["parse"] += 1
            else:
                report.skipped["parse"] += 1

            current_stage = "chunk"
            chunks_path = ws.chunks_dir / cache_name(entry["paper_id"])
            if "chunk" in forced or not _is_done(entry, "chunk", fps["chunk"], chunks_path):
                if parsed is None:
                    parsed = ParsedPaper.from_dict(json.loads(parsed_path.read_text()))
                chunks = chunk_paper(
                    parsed, config.chunking.target_tokens, config.chunking.overlap_tokens
                )
                write_json_atomic(chunks_path, [c.to_dict() for c in chunks])
                entry["stages"]["chunk"] = {"fingerprint": fps["chunk"], "completed_at": _now()}
                entry["stats"]["chunks"] = len(chunks)
                report.ran["chunk"] += 1
            else:
                report.skipped["chunk"] += 1

            entry["error"] = None
            manifest.save()
        except Exception as e:  # one bad PDF must not stop the build
            message = f"{current_stage}: {type(e).__name__}: {e}"
            manifest.papers.setdefault(key, {"stages": {}, "stats": {}})["error"] = message
            manifest.save()
            report.failed.append((key, message))
    return report


def _check_unique_id(manifest: Manifest, key: str, paper_id: str, present: set[str]) -> None:
    # Entries for files no longer in corpus/ do not count; sync removes them.
    for other_key, other in manifest.papers.items():
        if other_key != key and other_key in present and other.get("paper_id") == paper_id:
            raise ValueError(f"paper id {paper_id} already used by {other_key}")


@dataclass
class PaperStatus:
    key: str
    paper_id: str | None
    title: str
    pages: int | None
    sections: int | None
    chunks: int | None
    state: str  # built, stale, failed, missing, new
    detail: str = ""


def paper_statuses(ws: Workspace, config: Config) -> list[PaperStatus]:
    manifest = Manifest.load(ws.manifest_path)
    rows = []
    present = {ws.rel(p): p for p in ws.corpus_files()}
    for key in sorted(set(present) | set(manifest.papers)):
        entry = manifest.papers.get(key)
        stats = (entry or {}).get("stats", {})
        if key not in present:
            state, detail = "missing", "file removed from corpus/"
        elif entry is None:
            state, detail = "new", "not built yet"
        elif entry.get("error"):
            state, detail = "failed", entry["error"]
        else:
            fps = _fingerprints(file_sha256(present[key]), config)
            done = all(entry["stages"].get(s, {}).get("fingerprint") == fps[s] for s in STAGES)
            state, detail = ("built", "") if done else ("stale", "rerun init")
            if stats.get("used_page_fallback"):
                detail = "no sections found; page-based chunks"
        rows.append(
            PaperStatus(
                key=key,
                paper_id=(entry or {}).get("paper_id"),
                title=stats.get("title", ""),
                pages=stats.get("pages"),
                sections=stats.get("sections"),
                chunks=stats.get("chunks"),
                state=state,
                detail=detail,
            )
        )
    return rows


def section_kind_counts(ws: Workspace) -> dict[str, int]:
    counts: dict[str, int] = {}
    for path in sorted(ws.chunks_dir.glob("*.json")):
        for chunk in json.loads(path.read_text()):
            counts[chunk["section_kind"]] = counts.get(chunk["section_kind"], 0) + 1
    return counts
