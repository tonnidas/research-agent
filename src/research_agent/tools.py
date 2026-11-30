"""Corpus tools: search and read the knowledge base. No answering, no writes, no LLM calls
(the reranker is the only model call).

The MCP server exposes these functions as tools; the chat agent calls them through it.
Every function returns plain JSON-ready dicts.
"""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass

from .core.config import Config
from .core.db import ChunkHit, GraphStore, to_jsonable
from .core.models import Embedder, embedder
from .retrieval.evidence import pages
from .retrieval.graph import graph_retrieve, norm, safe_cypher
from .retrieval.search import Search

MAX_K = 20
MAX_ROWS = 50
MAX_PATHS = 500  # paths read for one neighborhood

# Links between passages and the graph; not in the relationship patterns of schema_summary.
STRUCTURAL = [
    "(:Chunk)-[:PART_OF]->(:Paper)",
    "(:Chunk)-[:NEXT]->(:Chunk)",
    "(:Method|Dataset|Problem|Concept)-[:MENTIONED_IN]->(:Chunk)",
]
_REL_TYPES = re.compile(r"\[[^\]]*?:\s*([A-Za-z_][A-Za-z0-9_|:\s]*)")
_LABELS = re.compile(r"\(\s*\w*\s*:\s*([A-Za-z_][A-Za-z0-9_|:]*)")
_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")

# Properties the agent can use when writing Cypher (see graph_schema).
PROPERTIES = {
    "Paper": "id (arXiv ID), title, year, venue, doi, num_pages",
    "Chunk": "id (paper:section:index), text, section_title, section_kind, page_start, page_end",
    "Method, Dataset, Problem, Concept": "id (normalized name), name, aliases",
    "Researcher": "id, name, orcid",
    "Institution": "id, name, country",
    "extracted relationships": "source_chunk_ids (passages that state it), support (their count)",
    "AUTHORED": "position (byline order)",
}


@dataclass
class Corpus:
    """What the tools need: the store, the embedder, and the search settings."""

    store: GraphStore
    emb: Embedder
    search: Search


def open_corpus(config: Config) -> Corpus:
    return Corpus(GraphStore.connect(config), embedder(config), Search.from_config(config))


def passage(h: ChunkHit) -> dict:
    return {
        "chunk_id": h.id,
        "paper_id": h.paper_id,
        "paper_title": h.paper_title,
        "section": h.section_title,
        "section_kind": h.section_kind,
        "pages": pages(h),
        "page_start": h.page_start,
        "page_end": h.page_end,
        "text": h.text,
        "score": round(h.score, 4),
    }


def _k(k: int) -> int:
    return max(1, min(MAX_K, k))


def search_passages(c: Corpus, query: str, k: int = 8) -> dict:
    hits = c.search.passages(c.store, c.emb, query, c.search.candidates)
    return {"query": query, "passages": [passage(h) for h in c.search.rank(query, hits, _k(k))]}


def search_graph(c: Corpus, question: str, k: int = 8) -> dict:
    # Templates only: when no entity in the question is in the graph, the caller can
    # search passages, look names up with find_entity, or write Cypher with run_cypher.
    g = graph_retrieve(c.store, question, c.search.candidates, llm=None)
    hits = c.search.rank(question, g.hits, _k(k))
    out = {
        "question": question,
        "linked_entities": [{"label": x.label, "id": x.id, "name": x.name} for x in g.linked],
        "paths": g.paths,
        "facts": [{"text": f.text, "chunk_ids": f.chunk_ids} for f in g.facts],
        "passages": [passage(h) for h in hits],
    }
    if not g.linked:
        out["note"] = "No entity named in the question was found in the graph."
    elif not hits:
        out["note"] = "Entities were found, but no graph path led to supporting passages."
    return out


def _schema_names(c: Corpus) -> tuple[set[str], set[str]]:
    """Node labels and relationship types that exist (live schema plus structural links)."""
    labels, types = {"Chunk"}, {"PART_OF", "NEXT", "MENTIONED_IN"}
    for line in c.store.schema_summary().splitlines():
        m = re.fullmatch(r"\(:(\w+)\)-\[:(\w+)\]->\(:(\w+)\)", line.strip())
        if m:
            labels |= {m[1], m[3]}
            types.add(m[2])
    labels |= {"Method", "Dataset", "Problem", "Concept"}
    return labels, types


def graph_schema(c: Corpus) -> dict:
    return {
        "patterns": c.store.schema_summary().splitlines() + STRUCTURAL,
        "properties": PROPERTIES,
        "rules": [
            "Read-only: MATCH, OPTIONAL MATCH, WHERE, WITH, RETURN, ORDER BY, LIMIT.",
            "Return paths (MATCH p = ...) or relationships to get source_chunk_ids.",
            "Entity names come from extraction; get exact names with find_entity first.",
            f"At most {MAX_ROWS} rows; LIMIT {MAX_ROWS} is added if missing.",
        ],
    }


def run_cypher(c: Corpus, cypher: str) -> dict:
    query = safe_cypher(cypher)  # raises ValueError on anything but one read query
    labels, types = _schema_names(c)
    used_types = {n for g in _REL_TYPES.findall(query) for n in _NAME.findall(g)}
    used_labels = {n for g in _LABELS.findall(query) for n in _NAME.findall(g)}
    if used_types - types or used_labels - labels:
        raise ValueError(
            f"unknown relationship types {sorted(used_types - types)} or labels "
            f"{sorted(used_labels - labels)}; valid types: {sorted(types)}; "
            f"valid labels: {sorted(labels)}"
        )
    records = c.store.run_read_only(query)
    rows = [{k: to_jsonable(v) for k, v in r.items()} for r in records[:MAX_ROWS]]
    return {"cypher": query, "rows": rows, "count": len(rows)}


def get_passage(c: Corpus, chunk_id: str, context: int = 0) -> dict:
    """context=1 also returns the passages just before and after it in the section."""
    hits = c.store.chunks_by_ids([chunk_id])
    if not hits:
        raise ValueError(f"no passage {chunk_id}")
    out = passage(hits[0])
    out.pop("score")
    if context:
        prev_id, next_id = c.store.chunk_neighbors(chunk_id)
        around = {h.id: h for h in c.store.chunks_by_ids([i for i in (prev_id, next_id) if i])}
        out["before"] = around[prev_id].text if prev_id in around else None
        out["after"] = around[next_id].text if next_id in around else None
    return out


def list_papers(c: Corpus) -> dict:
    return {"papers": c.store.list_papers()}


def get_paper(c: Corpus, paper_id: str) -> dict:
    detail = c.store.paper_detail(paper_id)
    if detail is None:
        raise ValueError(f"no paper {paper_id}; list_papers shows the IDs")
    return detail


def match_entity(catalog: list[dict], query: str) -> tuple[dict | None, list[dict]]:
    """Exact name or alias match first; otherwise the closest names as suggestions."""
    q = norm(query).strip()
    exact = [
        r for r in catalog if q in {norm(n).strip() for n in [r["name"], *(r["aliases"] or [])]}
    ]
    if exact:
        # Prefer extracted entities over papers or researchers with the same name.
        exact.sort(key=lambda r: r["label"] in ("Paper", "Researcher"))
        return exact[0], exact[1:]
    names = {}
    for r in catalog:
        for n in [r["name"], *(r["aliases"] or [])]:
            if n:
                names.setdefault(norm(n).strip(), r)
    close = difflib.get_close_matches(q, list(names), n=5, cutoff=0.6)
    seen, suggestions = set(), []
    for cand in close:
        r = names[cand]
        if (r["label"], r["id"]) not in seen:
            seen.add((r["label"], r["id"]))
            suggestions.append(r)
    return None, suggestions


def find_entity(c: Corpus, name: str) -> dict:
    match, others = match_entity(c.store.entity_catalog(), name)
    return {"match": match, "others": others}


def _snippet(text: str, name: str, width: int = 120) -> str:
    i = text.lower().find(name.lower())
    if i < 0:
        return " ".join(text.split())[: 2 * width]
    return " ".join(text[max(0, i - width) : i + len(name) + width].split())


def neighborhood(store: GraphStore, entity: dict, hops: int) -> dict:
    """Nodes and edges within hops of entity; each edge carries a snippet of its evidence."""
    paths = store.expand_paths(entity["label"], entity["id"], hops, MAX_PATHS)
    nodes = {entity["id"]: {"label": entity["label"], "id": entity["id"], "name": entity["name"]}}
    edges: dict[tuple, dict] = {}
    for p in paths:
        for n in p["nodes"]:
            nodes.setdefault(n["id"], n)
        for r in p["rels"]:
            edges.setdefault(
                (r["start"], r["type"], r["end"]),
                {
                    "type": r["type"],
                    "start": r["start"],
                    "end": r["end"],
                    "chunk_ids": r["source_chunk_ids"],
                    "evidence": "",
                },
            )
    first_chunks = {e["chunk_ids"][0] for e in edges.values() if e["chunk_ids"]}
    texts = {h.id: h.text for h in store.chunks_by_ids(sorted(first_chunks))}
    for e in edges.values():
        if e["chunk_ids"] and e["chunk_ids"][0] in texts:
            other = nodes[e["end"] if e["start"] == entity["id"] else e["start"]]["name"]
            e["evidence"] = _snippet(texts[e["chunk_ids"][0]], other)
    return {
        "center": nodes[entity["id"]],
        "nodes": list(nodes.values()),
        "edges": list(edges.values()),
    }


def get_neighborhood(c: Corpus, entity_id: str, label: str, hops: int = 1) -> dict:
    entity = next(
        (r for r in c.store.entity_catalog() if r["label"] == label and r["id"] == entity_id),
        None,
    )
    if entity is None:
        raise ValueError(f"no {label} with id {entity_id}; use find_entity first")
    return neighborhood(c.store, entity, max(1, min(3, hops)))
