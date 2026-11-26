"""Graph retrieval: link entities in the question, find graph paths, gather evidence.

Template queries come first: paths of up to 3 hops from each linked entity, plus
shortest paths between pairs of linked entities. When nothing links, the LLM writes a
read-only Cypher query (Text2Cypher). Either way the answer step only sees chunks: each
path's relationships carry the chunk IDs that support them.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

from langchain_core.language_models import BaseChatModel
from neo4j.graph import Node, Path, Relationship
from pydantic import BaseModel

from ..db import ChunkHit, GraphStore, node_to_dict, path_to_dict, rel_to_dict

MAX_HOPS = 3
PATH_LIMIT = 300
TOP_PATHS = 12
SHOWN_PATHS = 3

# Question words that say which kind of node the answer is.
_WANTED_WORDS: dict[str, tuple[str, ...]] = {
    "Dataset": ("dataset", "datasets", "benchmark", "benchmarks", "evaluated on"),
    "Method": (
        "method",
        "methods",
        "model",
        "models",
        "approach",
        "approaches",
        "baseline",
        "baselines",
        "framework",
        "algorithm",
    ),
    "Problem": (
        "problem",
        "problems",
        "issue",
        "issues",
        "limitation",
        "limitations",
        "challenge",
        "address",
        "addresses",
        "solve",
    ),
    "Researcher": ("author", "authors", "researcher", "researchers", "who wrote", "who "),
    "Paper": ("paper", "papers", "work", "works", "publication", "cite", "cites", "cited"),
    "Institution": (
        "institution",
        "institutions",
        "university",
        "universities",
        "affiliation",
        "affiliated",
    ),
    "Concept": ("concept", "concepts", "technique", "techniques", "idea"),
}
# Labels that add noise when the question does not ask for them.
_NOISY = {"Researcher", "Institution"}

TEXT2CYPHER_PROMPT = """You write one read-only Cypher query for a Neo4j knowledge graph of \
machine learning papers.

Graph schema (relationship patterns):
{schema}

Every node has `id` and `name` (Paper also has `title`, `year`, `venue`). Extracted
relationships have `source_chunk_ids`.

Rules:
- Use only MATCH, OPTIONAL MATCH, WHERE, WITH, RETURN, ORDER BY, LIMIT.
- Return paths when you can, for example MATCH p = (...)-[...]-(...) RETURN p.
- Match names case-insensitively, for example WHERE toLower(m.name) CONTAINS 'gcn'.
- End with LIMIT 50."""

_FORBIDDEN = re.compile(
    r"\b(CREATE|MERGE|DELETE|DETACH|SET|REMOVE|DROP|LOAD|CALL|FOREACH|USE|GRANT|DENY|"
    r"REVOKE|ALTER|TERMINATE|SHOW|START|STOP)\b",
    re.IGNORECASE,
)


class _Cypher(BaseModel):
    cypher: str


@dataclass
class Linked:
    label: str
    id: str
    name: str
    matched: str


@dataclass
class Fact:
    """A graph relationship (or Text2Cypher row) and the chunks that state it."""

    text: str
    chunk_ids: list[str] = field(default_factory=list)


def render_facts(facts: list[Fact], hits: list[ChunkHit]) -> list[str]:
    """Facts with the passage numbers of the given hits, for the answer prompt.

    Facts with no supporting passage among the hits are dropped: the answer must
    cite a passage for every claim, and models cite such facts anyway.
    """
    number = {h.id: i for i, h in enumerate(hits, start=1)}
    out = []
    for f in facts:
        refs = "".join(f"[{number[c]}]" for c in f.chunk_ids if c in number)
        if refs:
            out.append(f"{f.text} {refs}")
    return out


@dataclass
class GraphResult:
    hits: list[ChunkHit]
    facts: list[Fact]
    paths: list[str]
    linked: list[Linked] = field(default_factory=list)
    cypher: str | None = None
    note: str | None = None


def _norm(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower()
    return " " + " ".join(re.sub(r"[^a-z0-9]+", " ", text).split()) + " "


def wanted_labels(question: str) -> set[str]:
    q = f" {question.lower()} "
    return {label for label, words in _WANTED_WORDS.items() if any(w in q for w in words)}


def answer_label(question: str) -> str | None:
    """The kind of node the question asks for: the label whose keyword comes first,
    as in "Which datasets ... methods ...". None if no keyword appears."""
    q = f" {question.lower()} "
    found = []
    for label, words in _WANTED_WORDS.items():
        positions = [q.find(w) for w in words if w in q]
        if positions:
            found.append((min(positions), label))
    return min(found)[1] if found else None


def link_entities(question: str, catalog: list[dict]) -> list[Linked]:
    """Catalog entries whose name or alias appears in the question as whole words.

    Overlapping matches keep the longest span, so "graph attention networks" wins over
    a shorter entity inside it. Names of 1-2 characters must match case-sensitively.
    """
    qn = _norm(question)
    spans = []
    for row in catalog:
        for name in {row["name"], *(row.get("aliases") or [])}:
            if not name:
                continue
            n = _norm(name).strip()
            if len(n) < 2:
                continue
            if len(n) <= 2 and not re.search(rf"\b{re.escape(name)}s?\b", question):
                continue
            for form in (n, n + "s"):
                i = qn.find(f" {form} ")
                if i >= 0:
                    spans.append((i, i + len(form) + 1, row, name))
                    break
    spans.sort(key=lambda s: (-(s[1] - s[0]), s[0]))
    taken: list[tuple[int, int]] = []
    linked: dict[tuple[str, str], Linked] = {}
    for start, end, row, name in spans:
        if any(start < e and s < end for s, e in taken):
            continue
        taken.append((start, end))
        linked.setdefault(
            (row["label"], row["id"]), Linked(row["label"], row["id"], row["name"], name)
        )
    return list(linked.values())


def score_path(
    path: dict,
    linked_ids: set[str],
    wanted: set[str],
    connecting: bool,
    target: str | None = None,
) -> float:
    nodes = path["nodes"]
    score = -0.7 * len(path["rels"])
    for n in nodes[1:]:
        if n["id"] in linked_ids:
            score += 3.0
        if n["label"] in wanted:
            score += 1.0
        if n["label"] == target:
            score += 2.0
        if n["label"] in _NOISY and n["label"] not in wanted:
            score -= 1.0
    if target and nodes[-1]["label"] == target:
        score += 3.0
    supports = [r["support"] or 1 for r in path["rels"] if r["source_chunk_ids"]]
    if supports:
        score += 0.2 * min(min(supports), 5)
    if connecting:
        score += 4.0
    return score


def format_path(path: dict) -> str:
    """Path with arrows that follow each relationship's direction."""
    nodes = path["nodes"]
    out = f"{nodes[0]['label']}:{nodes[0]['name']}"
    for rel, (a, b) in zip(path["rels"], zip(nodes, nodes[1:], strict=False), strict=False):
        forward = rel["start"] == a["id"]
        arrow = f" -{rel['type']}-> " if forward else f" <-{rel['type']}- "
        out += f"{arrow}{b['label']}:{b['name']}"
    return out


def _fact(rel: dict, names: dict[str, str]) -> str:
    return (
        f"{names.get(rel['start'], rel['start'])} {rel['type']} {names.get(rel['end'], rel['end'])}"
    )


def _records_to_paths(records) -> tuple[list[dict], list[str]]:
    """Paths from any nodes, relationships, or paths in Text2Cypher results; other
    values come back as plain rows."""
    paths, rows = [], []
    for record in records:
        plain = {}
        for key, value in record.items():
            if isinstance(value, Path):
                paths.append(path_to_dict(value))
            elif isinstance(value, Relationship):
                paths.append(
                    {
                        "nodes": [node_to_dict(value.start_node), node_to_dict(value.end_node)],
                        "rels": [rel_to_dict(value)],
                    }
                )
            elif isinstance(value, Node):
                paths.append({"nodes": [node_to_dict(value)], "rels": []})
            else:
                plain[key] = value
        if plain:
            rows.append(", ".join(f"{k}: {v}" for k, v in plain.items()))
    return paths, rows


def safe_cypher(cypher: str) -> str:
    """Reject anything but a read query, and cap the row count."""
    text = cypher.strip().rstrip(";").strip()
    text = re.sub(r"^```(?:cypher)?|```$", "", text).strip()
    if ";" in text:
        raise ValueError("multiple statements are not allowed")
    if _FORBIDDEN.search(text):
        raise ValueError("only read queries are allowed")
    if not re.match(r"(?is)^(OPTIONAL\s+)?MATCH\b|^WITH\b", text):
        raise ValueError("query must start with MATCH or WITH")
    if not re.search(r"(?i)\bLIMIT\s+\d+\s*$", text):
        text += " LIMIT 50"
    return text


def text2cypher(store: GraphStore, llm: BaseChatModel, question: str) -> tuple[str, list]:
    structured = llm.with_structured_output(_Cypher, method="json_schema")
    generated = structured.invoke(
        [
            ("system", TEXT2CYPHER_PROMPT.format(schema=store.schema_summary())),
            ("human", question),
        ]
    )
    cypher = safe_cypher(generated.cypher)
    return cypher, store.run_read_only(cypher)


def graph_retrieve(
    store: GraphStore, question: str, k: int, llm: BaseChatModel | None = None
) -> GraphResult:
    catalog = store.entity_catalog()
    linked = link_entities(question, catalog)
    wanted = wanted_labels(question)
    target = answer_label(question)
    linked_ids = {x.id for x in linked}

    scored: list[tuple[float, dict]] = []
    for x in linked:
        for p in store.expand_paths(x.label, x.id, MAX_HOPS, PATH_LIMIT):
            scored.append((score_path(p, linked_ids, wanted, False, target), p))
    for i, a in enumerate(linked):
        for b in linked[i + 1 :]:
            pair = ((a.label, a.id), (b.label, b.id))
            for p in store.shortest_paths(*pair, MAX_HOPS + 1):
                scored.append((score_path(p, linked_ids, wanted, True, target), p))
            # Shared neighbors of the asked-for kind ("datasets used by both A and B").
            if target and target not in (a.label, b.label):
                for p in store.paths_through(*pair, target):
                    scored.append((score_path(p, linked_ids, wanted, True, target) + 2.0, p))

    cypher, rows, note = None, [], None
    if not scored and llm is not None:
        try:
            cypher, records = text2cypher(store, llm, question)
            paths, rows = _records_to_paths(records)
            scored = [(1.0, p) for p in paths]
        except Exception as e:  # a bad generated query falls through to "no evidence"
            note = f"Text2Cypher failed: {type(e).__name__}: {e}"

    # Best paths first, one copy of each node sequence.
    seen, top = set(), []
    for score, p in sorted(scored, key=lambda sp: -sp[0]):
        key = tuple(n["id"] for n in p["nodes"])
        if key not in seen:
            seen.add(key)
            top.append((score, p))
        if len(top) >= TOP_PATHS:
            break

    # Evidence: chunks behind each path's relationships, weighted by path score.
    weight: dict[str, float] = {}
    rel_chunks: dict[tuple, list[str]] = {}
    for score, p in top:
        w = max(score, 0.1)
        for rel in p["rels"]:
            chunks = rel["source_chunk_ids"]
            if not chunks:
                paper = next(
                    (
                        n["id"]
                        for n in p["nodes"]
                        if n["label"] == "Paper" and n["id"] in (rel["start"], rel["end"])
                    ),
                    None,
                )
                front = store.front_chunk(paper) if paper and rel["type"] == "AUTHORED" else None
                chunks = [front] if front else []
            rel_chunks[(rel["start"], rel["type"], rel["end"])] = chunks
            for c in chunks:
                weight[c] = weight.get(c, 0.0) + w
        if not p["rels"]:  # a lone node from Text2Cypher
            node = p["nodes"][0]
            for c in store.mention_chunks(node["label"], node["id"]):
                weight[c] = weight.get(c, 0.0) + w

    chosen = [c for c, _ in sorted(weight.items(), key=lambda cw: -cw[1])[:k]]
    hits = store.chunks_by_ids(chosen)

    names = {n["id"]: n["name"] for _, p in top for n in p["nodes"]}
    facts, done = [], set()
    for _, p in top:
        for rel in p["rels"]:
            key = (rel["start"], rel["type"], rel["end"])
            if key not in done:
                done.add(key)
                facts.append(Fact(_fact(rel, names), rel_chunks.get(key, [])))
    facts += [Fact(f"Query row: {r}") for r in rows[:20]]

    return GraphResult(
        hits=hits,
        facts=facts,
        paths=[format_path(p) for _, p in top[:SHOWN_PATHS] if p["rels"]],
        linked=linked,
        cypher=cypher,
        note=note,
    )
