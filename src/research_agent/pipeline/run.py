"""Runs the build stages per paper, skipping work whose inputs have not changed."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from ..config import Config
from ..db import EmbeddingMeta, GraphStore, StoreError
from ..models import Embedder, ModelError, embedder, model_id
from ..workspace import Manifest, Workspace, cache_name, file_sha256, write_json_atomic
from .chunk import CHUNKER_VERSION, chunk_paper
from .metadata import (
    METADATA_VERSION,
    OpenAlexClient,
    find_citations,
    parse_work,
    references_text,
)
from .parse import PARSER_VERSION, ParsedPaper, parse_pdf

STAGES = ("parse", "chunk", "embed", "metadata")
# Bump when the stored chunk properties or embedding input change.
EMBED_VERSION = 1


class BuildError(Exception):
    """Stops the whole build (for example Neo4j or the embedding model is unreachable)."""


@dataclass
class BuildReport:
    ran: dict[str, int] = field(default_factory=lambda: dict.fromkeys(STAGES, 0))
    skipped: dict[str, int] = field(default_factory=lambda: dict.fromkeys(STAGES, 0))
    failed: list[tuple[str, str]] = field(default_factory=list)
    files: int = 0
    citations: int | None = None
    graph: dict[str, int] = field(default_factory=dict)


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _fingerprints(sha256: str, config: Config) -> dict[str, str]:
    parse_fp = f"{sha256}|parser={PARSER_VERSION}"
    c = config.chunking
    chunk_fp = (
        f"{parse_fp}|chunker={CHUNKER_VERSION}|target={c.target_tokens}|overlap={c.overlap_tokens}"
    )
    embed_fp = f"{chunk_fp}|embed={EMBED_VERSION}|model={model_id(config.models.embeddings)}"
    metadata_fp = f"{parse_fp}|metadata={METADATA_VERSION}"
    return {"parse": parse_fp, "chunk": chunk_fp, "embed": embed_fp, "metadata": metadata_fp}


class _EmbedResources:
    """Neo4j and embedding clients, opened on first use and checked for model changes."""

    def __init__(self, config, store_factory, embedder_factory, reset_allowed: bool):
        self._config = config
        self._store_factory = store_factory
        self._embedder_factory = embedder_factory
        self._reset_allowed = reset_allowed
        self.store: GraphStore | None = None
        self.embedder: Embedder | None = None
        self.wrote = False

    def open(self) -> tuple[GraphStore, Embedder]:
        if self.store is None:
            try:
                self.embedder = self._embedder_factory(self._config)
                current = EmbeddingMeta(self.embedder.id, self.embedder.dimension())
                self.store = self._store_factory(self._config)
            except (StoreError, ModelError) as e:
                raise BuildError(str(e)) from e
            except Exception as e:  # e.g. Ollama unreachable
                raise BuildError(f"embedding model unavailable: {type(e).__name__}: {e}") from e
            existing = self.store.embedding_meta()
            if existing and existing != current:
                if not self._reset_allowed:
                    raise BuildError(
                        f"the index was built with {existing.model} ({existing.dimension} dims) "
                        f"but config uses {current.model} ({current.dimension} dims). "
                        "Vectors from different models cannot be mixed; "
                        "run init --stage embed to re-embed every paper."
                    )
                self.store.drop_embeddings()
            self.store.ensure_schema(current)
            self.store.ensure_graph_constraints()
        return self.store, self.embedder

    def close(self) -> None:
        if self.store is not None:
            if self.wrote:
                self.store.await_index()
            self.store.close()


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
    store_factory: Callable[[Config], GraphStore] | None = None,
    embedder_factory: Callable[[Config], Embedder] | None = None,
    metadata_client_factory: Callable[[Config], OpenAlexClient] | None = None,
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
    # Re-embedding with a new model is allowed only when every paper is re-embedded.
    resources = _EmbedResources(
        config,
        store_factory or GraphStore.connect,
        embedder_factory or embedder,
        reset_allowed="embed" in forced and limit is None,
    )
    openalex = None
    if config.metadata.enabled:
        factory = metadata_client_factory or (lambda c: OpenAlexClient(c.metadata.mailto))
        openalex = factory(config)
    try:
        for path in files:
            _build_one(
                ws, config, manifest, path, forced, present, resources, openalex, report, on_file
            )
        if resources.store is not None:
            if openalex is not None:
                edges = find_citations(_citation_inputs(ws, manifest, present))
                resources.store.set_citations(sorted(edges))
                report.citations = len({(a, b) for a, b, _ in edges})
            report.graph = resources.store.graph_counts()
    finally:
        resources.close()
        if openalex is not None:
            openalex.close()
    return report


def _citation_inputs(ws: Workspace, manifest: Manifest, present: set[str]) -> dict[str, dict]:
    papers = {}
    for key in present:
        entry = manifest.papers.get(key) or {}
        pid = entry.get("paper_id")
        if not pid or entry.get("error"):
            continue
        meta = _cached_metadata(_read_metadata_cache(ws, pid) or {}) or {}
        parsed_path = ws.parsed_dir / cache_name(pid)
        refs = ""
        if parsed_path.exists():
            refs = references_text(ParsedPaper.from_dict(json.loads(parsed_path.read_text())))
        papers[pid] = {
            "openalex_id": meta.get("openalex_id"),
            "referenced_works": meta.get("referenced_works", []),
            "title": meta.get("title") or entry.get("stats", {}).get("title", ""),
            "references_text": refs,
        }
    return papers


def _cached_metadata(cached: dict) -> dict | None:
    if not cached.get("work"):
        return None
    return parse_work(cached["work"], cached["matched_by"]).to_dict()


def _read_metadata_cache(ws: Workspace, paper_id: str) -> dict | None:
    path = ws.metadata_dir / cache_name(paper_id)
    return json.loads(path.read_text()) if path.exists() else None


def _build_one(
    ws, config, manifest, path, forced, present, resources, openalex, report, on_file
) -> None:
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
            manifest.save()
            report.ran["chunk"] += 1
        else:
            report.skipped["chunk"] += 1

        current_stage = "embed"
        store, emb = resources.open()
        pid = entry["paper_id"]
        done = _is_done(entry, "embed", fps["embed"], chunks_path) and (
            store.paper_chunk_count(pid) == entry["stats"].get("chunks")
        )
        if "embed" in forced or not done:
            chunks = json.loads(chunks_path.read_text())
            vectors = emb.embed_documents([c["text"] for c in chunks])
            paper = {
                "id": pid,
                "title": entry["stats"].get("title", ""),
                "file": key,
                "num_pages": entry["stats"].get("pages"),
            }
            store.replace_paper_chunks(paper, chunks, vectors)
            resources.wrote = True
            entry["stages"]["embed"] = {"fingerprint": fps["embed"], "completed_at": _now()}
            report.ran["embed"] += 1
        else:
            report.skipped["embed"] += 1

        current_stage = "metadata"
        cache_path = ws.metadata_dir / cache_name(pid)
        if openalex is None:
            report.skipped["metadata"] += 1
        elif (
            "metadata" in forced
            or not _is_done(entry, "metadata", fps["metadata"], cache_path)
            or store.paper_metadata_status(pid) is None
        ):
            # The cache holds the raw OpenAlex response, so parsing changes need no refetch.
            cached = None if "metadata" in forced else _read_metadata_cache(ws, pid)
            if cached is None or "work" not in cached:
                if parsed is None:
                    parsed = ParsedPaper.from_dict(json.loads(parsed_path.read_text()))
                found = openalex.find_work(parsed)
                cached = {"work": found[0], "matched_by": found[1]} if found else {"work": None}
                write_json_atomic(cache_path, cached)
            meta = _cached_metadata(cached)
            store.write_metadata(pid, meta)
            entry["stages"]["metadata"] = {"fingerprint": fps["metadata"], "completed_at": _now()}
            entry["stats"]["openalex"] = meta["openalex_id"] if meta else None
            if meta:
                entry["stats"]["authors"] = len(meta["authors"])
            report.ran["metadata"] += 1
        else:
            report.skipped["metadata"] += 1

        entry["error"] = None
        manifest.save()
    except BuildError:
        raise
    except Exception as e:  # one bad PDF must not stop the build
        message = f"{current_stage}: {type(e).__name__}: {e}"
        manifest.papers.setdefault(key, {"stages": {}, "stats": {}})["error"] = message
        manifest.save()
        report.failed.append((key, message))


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
            stages = [s for s in STAGES if s != "metadata" or config.metadata.enabled]
            done = all(entry["stages"].get(s, {}).get("fingerprint") == fps[s] for s in stages)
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
