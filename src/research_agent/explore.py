"""Entity lookup and neighborhood views for the explore command."""

from __future__ import annotations

import difflib
import html
import re
from dataclasses import dataclass, field
from pathlib import Path

from .db import GraphStore
from .retrieval.graph import _norm

MAX_PATHS = 500
COLORS = {
    "Paper": "#4e79a7",
    "Method": "#f28e2b",
    "Dataset": "#59a14f",
    "Problem": "#e15759",
    "Concept": "#b07aa1",
    "Researcher": "#9c755f",
    "Institution": "#bab0ac",
}


@dataclass
class Edge:
    type: str
    start: str
    end: str
    chunk_ids: list[str]
    evidence: str = ""


@dataclass
class Neighborhood:
    center: dict
    nodes: dict[str, dict]
    edges: list[Edge] = field(default_factory=list)


def find_entity(catalog: list[dict], query: str) -> tuple[dict | None, list[dict]]:
    """Exact name or alias match first; otherwise the closest names as suggestions."""
    q = _norm(query).strip()
    exact = [
        r for r in catalog if q in {_norm(n).strip() for n in [r["name"], *(r["aliases"] or [])]}
    ]
    if exact:
        # Prefer extracted entities over papers or researchers with the same name.
        exact.sort(key=lambda r: r["label"] in ("Paper", "Researcher"))
        return exact[0], exact[1:]
    names = {}
    for r in catalog:
        for n in [r["name"], *(r["aliases"] or [])]:
            if n:
                names.setdefault(_norm(n).strip(), r)
    close = difflib.get_close_matches(q, list(names), n=5, cutoff=0.6)
    seen, suggestions = set(), []
    for c in close:
        r = names[c]
        if (r["label"], r["id"]) not in seen:
            seen.add((r["label"], r["id"]))
            suggestions.append(r)
    return None, suggestions


def _snippet(text: str, name: str, width: int = 120) -> str:
    i = text.lower().find(name.lower())
    if i < 0:
        return " ".join(text.split())[: 2 * width]
    return " ".join(text[max(0, i - width) : i + len(name) + width].split())


def neighborhood(store: GraphStore, entity: dict, hops: int) -> Neighborhood:
    paths = store.expand_paths(entity["label"], entity["id"], hops, MAX_PATHS)
    nodes = {entity["id"]: {"label": entity["label"], "id": entity["id"], "name": entity["name"]}}
    edges: dict[tuple, Edge] = {}
    for p in paths:
        for n in p["nodes"]:
            nodes.setdefault(n["id"], n)
        for r in p["rels"]:
            edges.setdefault(
                (r["start"], r["type"], r["end"]),
                Edge(r["type"], r["start"], r["end"], r["source_chunk_ids"]),
            )
    first_chunks = [e.chunk_ids[0] for e in edges.values() if e.chunk_ids]
    texts = {h.id: h.text for h in store.chunks_by_ids(sorted(set(first_chunks)))}
    for e in edges.values():
        if e.chunk_ids and e.chunk_ids[0] in texts:
            other = nodes[e.end if e.start == entity["id"] else e.start]["name"]
            e.evidence = _snippet(texts[e.chunk_ids[0]], other)
    return Neighborhood(nodes[entity["id"]], nodes, list(edges.values()))


def grouped(nb: Neighborhood) -> dict[str, list[tuple[dict, Edge]]]:
    """Direct neighbors of the center, grouped as "TYPE ->" or "<- TYPE"."""
    groups: dict[str, list] = {}
    center = nb.center["id"]
    for e in nb.edges:
        if e.start == center:
            groups.setdefault(f"-{e.type}->", []).append((nb.nodes[e.end], e))
        elif e.end == center:
            groups.setdefault(f"<-{e.type}-", []).append((nb.nodes[e.start], e))
    for items in groups.values():
        items.sort(key=lambda ne: (-len(ne[1].chunk_ids), ne[0]["name"].lower()))
    return dict(sorted(groups.items()))


def neighborhood_from_dict(data: dict) -> Neighborhood:
    """Rebuild a Neighborhood from the API's JSON (the UIs render it)."""
    nodes = {n["id"]: n for n in data["nodes"]}
    nodes.setdefault(data["center"]["id"], data["center"])
    return Neighborhood(data["center"], nodes, [Edge(**e) for e in data["edges"]])


def write_html(nb: Neighborhood, path: Path) -> None:
    path.write_text(to_html(nb))


def to_html(nb: Neighborhood) -> str:
    from pyvis.network import Network

    net = Network(height="800px", width="100%", directed=True, cdn_resources="in_line")
    for nid, n in nb.nodes.items():
        net.add_node(
            nid,
            label=n["name"][:40],
            title=f"{n['label']}: {n['name']}",
            color=COLORS.get(n["label"], "#999999"),
            size=30 if nid == nb.center["id"] else 15,
        )
    for e in nb.edges:
        tooltip = e.type
        if e.evidence:
            tooltip += f"\n{e.evidence}\n({', '.join(e.chunk_ids[:3])})"
        net.add_edge(e.start, e.end, label=e.type, title=html.escape(tooltip))
    net.toggle_physics(True)
    return net.generate_html()


def safe_filename(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("_") or "graph"
