"""Runs the build stages per paper, skipping work whose inputs have not changed."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from ..config import Config
from ..db import EmbeddingMeta, GraphStore, StoreError
from ..models import Embedder, ModelError, chat_model, embedder, model_id
from ..workspace import Manifest, Workspace, cache_name, file_sha256, write_json_atomic
from .chunk import CHUNKER_VERSION, chunk_paper
from .extract import EXTRACT_VERSION, ChunkExtraction, extract_chunk
from .metadata import (
    METADATA_VERSION,
    OpenAlexClient,
    find_citations,
    parse_work,
    references_text,
)
from .parse import PARSER_VERSION, ParsedPaper, parse_pdf
from .resolve import RESOLVE_VERSION, apply, identity, resolve

STAGES = ("parse", "chunk", "embed", "metadata", "extract")
# Stages that run once over the whole corpus, after the per-paper stages.
CORPUS_STAGES = ("resolve",)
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
    resolution: dict[str, int] | None = None
    papers_written: int = 0
    # Files deleted from corpus/ whose papers sync removed from the graph.
    removed: list[str] = field(default_factory=list)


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
    x = config.extraction
    extract_fp = f"{chunk_fp}|extract={EXTRACT_VERSION}|kinds={','.join(sorted(x.section_kinds))}"
    return {
        "parse": parse_fp,
        "chunk": chunk_fp,
        "embed": embed_fp,
        "metadata": metadata_fp,
        "extract": extract_fp,
    }


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


class _EmbedResources:
    """Neo4j and embedding clients, opened on first use and checked for model changes."""

    def __init__(
        self, config, store_factory, embedder_factory, reset_allowed: bool, extractor_factory
    ):
        self._config = config
        self._store_factory = store_factory
        self._embedder_factory = embedder_factory
        self._extractor_factory = extractor_factory
        self._extractor = None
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

    def extractor(self):
        if self._extractor is None:
            try:
                self._extractor = self._extractor_factory(self._config)
            except ModelError as e:
                raise BuildError(str(e)) from e
        return self._extractor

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
    extractor_factory: Callable[[Config], object] | None = None,
) -> BuildReport:
    if stage is not None and stage not in STAGES + CORPUS_STAGES:
        choices = ", ".join(STAGES + CORPUS_STAGES)
        raise ValueError(f"unknown stage '{stage}'; choose from: {choices}")
    if rebuild:
        ws.clear_build_cache()
    ws.ensure_subdirs()
    # Forcing a stage also reruns every stage after it.
    forced = set(STAGES[STAGES.index(stage) :]) if stage in STAGES else set()
    # Only the stage named in --stage bypasses its cache (OpenAlex responses, LLM
    # extractions); stages after it are rewritten from their caches.
    refresh = stage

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
        extractor_factory=extractor_factory or (lambda c: chat_model(c, "extractor")),
    )
    openalex = None
    if config.metadata.enabled:
        factory = metadata_client_factory or (lambda c: OpenAlexClient(c.metadata.mailto))
        openalex = factory(config)
    try:
        for path in files:
            _build_one(
                ws,
                config,
                manifest,
                path,
                forced,
                refresh,
                present,
                resources,
                openalex,
                report,
                on_file,
            )
        if resources.store is not None:
            if config.extraction.enabled:
                _resolve_and_write(ws, config, manifest, present, resources, refresh, report)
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


def _resolve_and_write(ws, config, manifest, present, resources, refresh, report) -> None:
    """Resolve entities across the corpus, then write each paper whose graph is stale."""
    papers: dict[str, list[ChunkExtraction]] = {}
    extracted_by: dict[str, dict[str, str]] = {}
    for key in sorted(present):
        entry = manifest.papers.get(key) or {}
        pid = entry.get("paper_id")
        path = ws.extraction_dir / cache_name(pid) if pid else None
        if not pid or entry.get("error") or "extract" not in entry.get("stages", {}):
            continue
        if path is None or not path.exists():
            continue
        cache = json.loads(path.read_text())
        papers[pid] = [ChunkExtraction.from_dict(v["result"]) for v in cache.values()]
        extracted_by[pid] = {cid: v.get("model", "unknown") for cid, v in cache.items()}
    all_extractions = [x for xs in papers.values() for x in xs]

    r = config.resolution
    if r.enabled:
        chunk_texts = {}
        for pid in papers:
            for c in json.loads((ws.chunks_dir / cache_name(pid)).read_text()):
                chunk_texts[c["id"]] = c["text"]
        decisions_path = ws.data_dir / "cache" / "resolution.json"
        stored = json.loads(decisions_path.read_text()) if decisions_path.exists() else {}
        same_setup = stored.get("version") == RESOLVE_VERSION
        decisions = stored.get("decisions", {}) if same_setup and refresh != "resolve" else {}
        _, emb = resources.open()
        resolution = resolve(
            all_extractions,
            chunk_texts,
            embed=emb.embed_documents if r.llm_confirm else None,
            llm=resources.extractor if r.llm_confirm else None,
            threshold=r.similarity_threshold,
            decision_cache=decisions,
        )
        write_json_atomic(decisions_path, {"version": RESOLVE_VERSION, "decisions": decisions})
        write_json_atomic(ws.data_dir / "cache" / "resolution_merges.json", resolution.merges)
    else:
        resolution = identity(all_extractions)
    report.resolution = resolution.stats

    store = resources.store
    for pid, extractions in papers.items():
        mapped = [apply(x, resolution) for x in extractions]
        aliases = {
            f"{c.label}|{c.id}": c.aliases
            for c in {(c.label, c.id): c for c in resolution.mapping.values()}.values()
        }
        used = {f"{e.label}|{e.id}" for x in mapped for e in x.entities}
        payload = {
            "extractions": [m.to_dict() for m in mapped],
            "aliases": {k: aliases[k] for k in sorted(used)},
            "extracted_by": extracted_by[pid],
        }
        fingerprint = _hash(json.dumps(payload, sort_keys=True))
        if refresh == "resolve" or store.paper_extract_fp(pid) != fingerprint:
            store.write_extraction(
                pid,
                payload["extractions"],
                payload["extracted_by"],
                fingerprint,
                payload["aliases"],
            )
            report.papers_written += 1


def _extract_paper(
    ws, config, entry, chunks_path, extraction_path, resources, *, use_cache, on_chunk
) -> list[ChunkExtraction]:
    """Extract every selected chunk, reusing cached results chunk by chunk.

    The cache is saved after each chunk, so an interrupted run loses at most one call.
    """
    chunks = [
        c
        for c in json.loads(chunks_path.read_text())
        if c["section_kind"] in config.extraction.section_kinds
    ]
    cache = json.loads(extraction_path.read_text()) if extraction_path.exists() else {}
    model = model_id(config.models.extractor)
    title = entry["stats"].get("title", "")
    results = []
    for i, chunk in enumerate(chunks, start=1):
        # The model is recorded, not keyed: switching models keeps existing results.
        cache_key = _hash(f"{EXTRACT_VERSION}|{title}|{chunk['text']}")
        hit = cache.get(chunk["id"])
        if use_cache and hit and hit["key"] == cache_key:
            results.append(ChunkExtraction.from_dict(hit["result"]))
            continue
        on_chunk(i, len(chunks))
        result = extract_chunk(resources.extractor(), chunk, entry["paper_id"], title)
        if not result.skipped:  # unparseable output is retried on the next run
            cache[chunk["id"]] = {"key": cache_key, "model": model, "result": result.to_dict()}
            write_json_atomic(extraction_path, cache)
        results.append(result)
    # Drop entries for chunks that no longer exist. Written even when empty, since the
    # file's presence marks the stage as done.
    keep = {c["id"] for c in chunks}
    write_json_atomic(extraction_path, {k: v for k, v in cache.items() if k in keep})
    return results


def _cached_metadata(cached: dict) -> dict | None:
    if not cached.get("work"):
        return None
    return parse_work(cached["work"], cached["matched_by"]).to_dict()


def _read_metadata_cache(ws: Workspace, paper_id: str) -> dict | None:
    path = ws.metadata_dir / cache_name(paper_id)
    return json.loads(path.read_text()) if path.exists() else None


def _build_one(
    ws, config, manifest, path, forced, refresh, present, resources, openalex, report, on_file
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
            cached = None if refresh == "metadata" else _read_metadata_cache(ws, pid)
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

        current_stage = "extract"
        extraction_path = ws.extraction_dir / cache_name(pid)
        if not config.extraction.enabled:
            report.skipped["extract"] += 1
        elif "extract" in forced or not _is_done(entry, "extract", fps["extract"], extraction_path):
            results = _extract_paper(
                ws,
                config,
                entry,
                chunks_path,
                extraction_path,
                resources,
                use_cache=refresh != "extract",
                on_chunk=lambda i, n: on_file and on_file(f"{key} (extract {i}/{n})"),
            )
            # The graph is written after resolution, once every paper is extracted.
            entry["stages"]["extract"] = {"fingerprint": fps["extract"], "completed_at": _now()}
            dropped: dict[str, int] = {}
            for r in results:
                for reason, n in r.dropped.items():
                    dropped[reason] = dropped.get(reason, 0) + n
            entry["stats"]["extraction"] = {
                "chunks": len(results),
                "entities": len({(e.label, e.id) for r in results for e in r.entities}),
                "relations": len(
                    {(x.type, x.source.id, x.target.id) for r in results for x in r.relations}
                ),
                "dropped": dropped,
            }
            report.ran["extract"] += 1
        else:
            report.skipped["extract"] += 1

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
            disabled = {
                "metadata": not config.metadata.enabled,
                "extract": not config.extraction.enabled,
            }
            stages = [s for s in STAGES if not disabled.get(s)]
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


def sync(
    ws: Workspace,
    config: Config,
    *,
    on_file: Callable[[str], None] | None = None,
    store_factory: Callable[[Config], GraphStore] | None = None,
    **factories,
) -> BuildReport:
    """Apply corpus changes: delete papers whose files are gone, then build the rest.

    New and changed files are handled by build, which skips unchanged ones.
    """
    ws.ensure_subdirs()
    manifest = Manifest.load(ws.manifest_path)
    present = {ws.rel(p) for p in ws.corpus_files()}
    gone = sorted(k for k in manifest.papers if k not in present)
    if gone:
        try:
            store = (store_factory or GraphStore.connect)(config)
        except StoreError as e:
            raise BuildError(str(e)) from e
        try:
            for key in gone:
                pid = manifest.papers[key].get("paper_id")
                if pid:
                    store.delete_paper(pid)
                    caches = (ws.parsed_dir, ws.chunks_dir, ws.metadata_dir, ws.extraction_dir)
                    for folder in caches:
                        (folder / cache_name(pid)).unlink(missing_ok=True)
                del manifest.papers[key]
                manifest.save()
        finally:
            store.close()
    report = build(ws, config, on_file=on_file, store_factory=store_factory, **factories)
    report.removed = gone
    return report
