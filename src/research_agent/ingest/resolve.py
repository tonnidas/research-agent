"""Entity resolution: merge mentions of the same method, dataset, problem, or concept.

Runs over the whole corpus after extraction:

1. Rules merge spelling variants (case, punctuation, plural) and abbreviations that
   the papers define, such as "Deep Graph Infomax (DGI)".
2. Embedding similarity of names proposes other candidate pairs within each label.
3. The LLM decides each candidate pair; decisions are cached.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field

from langchain_core.language_models import BaseChatModel
from pydantic import BaseModel

from .extract import ENTITY_TYPES, ChunkExtraction, Entity, Relation, entity_id

# Bump when the rules or the decision prompt change.
RESOLVE_VERSION = 2

# "Long Form (ABBR)" and "ABBR (Long Form)".
_LONG_ABBR_RE = re.compile(
    r"([A-Za-z][A-Za-z\- ]{2,80}?)\s*\(\s*([A-Za-z][A-Za-z0-9\-]{1,12})\s*\)"
)
_ABBR_LONG_RE = re.compile(r"\b([A-Z][A-Za-z0-9\-]{1,12})\s*\(\s*([A-Za-z][A-Za-z\- ]{2,80}?)\s*\)")

DECIDE_PROMPT = """You decide whether two names extracted from machine learning papers refer \
to the same {label}.

Answer same = true only if they are the same thing: one may be an abbreviation, a plural, \
a different spelling, or a longer form of the other. Answer false for different variants \
or members of a family (for example GraphSAGE-mean and GraphSAGE-pool, or GCN and \
GraphSAGE-GCN), and for a general idea versus a specific method."""


class _Decision(BaseModel):
    same: bool


def compact(name: str) -> str:
    """Case- and punctuation-free form used for exact-variant matching."""
    return re.sub(r"[^a-z0-9]", "", entity_id(name))


def singular(key: str) -> str:
    return key[:-1] if len(key) > 3 and key.endswith("s") and not key.endswith("ss") else key


def best_long_form(abbr: str, long_form: str) -> str | None:
    """Shortest tail of long_form that the abbreviation can stand for, or None.

    Schwartz-Hearst matching: the abbreviation's letters and digits appear in order in
    the long form, scanning from the end, and its first character starts a word.
    """
    short = re.sub(r"[^a-z0-9]", "", abbr.lower())
    if short.endswith("s") and len(short) > 2:
        short_options = [short, short[:-1]]  # "GCNs"
    else:
        short_options = [short]
    words = long_form.split()
    max_words = min(len(short) + 5, len(short) * 2)
    for s_form in short_options:
        if len(s_form) < 2:
            continue
        text = long_form.lower()
        si, li = len(s_form) - 1, len(text) - 1
        while si >= 0:
            c = s_form[si]
            while li >= 0 and (text[li] != c or (si == 0 and li > 0 and text[li - 1].isalnum())):
                li -= 1
            if li < 0:
                break
            si -= 1
            li -= 1
        if si >= 0:
            continue
        start = li + 1
        candidate = long_form[start:].strip()
        if 0 < len(candidate.split()) <= max_words and len(words) >= 1:
            return candidate
    return None


def abbreviation_pairs(texts: list[str]) -> set[tuple[str, str]]:
    """(abbreviation, long form) pairs defined in the texts, as compact keys.

    A long form defined with two different abbreviations is ambiguous and dropped: for
    example "graph contrastive learning (GCL)" names the field while "graph contrastive
    learning (GraphCL)" names one method.
    """
    pairs = _raw_abbreviation_pairs(texts)
    abbrs_per_long: dict[str, set[str]] = {}
    for abbr, long_form in pairs:
        abbrs_per_long.setdefault(long_form, set()).add(abbr)
    return {(a, lf) for a, lf in pairs if len(abbrs_per_long[lf]) == 1}


def _raw_abbreviation_pairs(texts: list[str]) -> set[tuple[str, str]]:
    pairs = set()
    for text in texts:
        for long_form, abbr in _LONG_ABBR_RE.findall(text):
            found = best_long_form(abbr, long_form)
            if found:
                pairs.add((singular(compact(abbr)), compact(found)))
        for abbr, long_form in _ABBR_LONG_RE.findall(text):
            found = best_long_form(abbr, long_form)
            if found and found == long_form.strip():
                pairs.add((singular(compact(abbr)), compact(found)))
    return pairs


class _UnionFind:
    def __init__(self, items):
        self.parent = {i: i for i in items}

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b) -> bool:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        self.parent[rb] = ra
        return True


@dataclass
class Canonical:
    label: str
    id: str
    name: str
    aliases: list[str]


@dataclass
class Resolution:
    # (label, mention id) -> canonical entity
    mapping: dict[tuple[str, str], Canonical]
    stats: dict[str, int] = field(default_factory=dict)
    merges: list[dict] = field(default_factory=list)


def is_family_variant(a: str, b: str) -> bool:
    """True for a method and its named variant, such as GCA and GCA-T or ProGCL and
    ProGCL-weight. The LLM tends to merge these; they are distinct entities."""
    ca, cb = compact(a), compact(b)
    if ca == cb:
        return False
    short, long_ = (a, b) if len(ca) < len(cb) else (b, a)
    cs, cl = compact(short), compact(long_)
    if not cl.startswith(cs):
        return False
    # A separator right after the shared prefix, or an acronym-style base name.
    rest = long_.strip()[len(short.strip()) :]
    if rest[:1] in "-–—_.":
        return True
    return not rest[:1].isspace() and sum(ch.isupper() for ch in short) >= 2


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def _context(name: str, texts: list[str], width: int = 160) -> str:
    low = name.lower()
    for t in texts:
        i = t.lower().find(low)
        if i >= 0:
            return " ".join(t[max(0, i - width) : i + len(name) + width].split())
    return ""


def resolve(
    extractions: list[ChunkExtraction],
    chunk_texts: dict[str, str],
    *,
    embed=None,
    llm: Callable[[], BaseChatModel] | None = None,
    threshold: float = 0.88,
    max_candidates: int = 3,
    decision_cache: dict | None = None,
) -> Resolution:
    """Map every extracted (label, id) to a canonical entity.

    embed(names) -> vectors and llm are optional; without them only rules apply.
    llm() returns the model; it is called only when a decision is not cached.
    decision_cache maps "label|name a|name b" to a bool and is updated in place.
    """
    decision_cache = {} if decision_cache is None else decision_cache
    counts: Counter = Counter()
    names: dict[tuple[str, str], Counter] = {}
    contexts: dict[tuple[str, str], list[str]] = {}
    for x in extractions:
        for e in x.entities:
            key = (e.label, e.id)
            counts[key] += 1
            names.setdefault(key, Counter())[e.name] += 1
            contexts.setdefault(key, []).append(chunk_texts.get(x.chunk_id, ""))

    uf = _UnionFind(list(counts))
    stats = Counter()
    merges = []

    def merge(a, b, how: str) -> None:
        if uf.union(a, b):
            stats[how] += 1
            merges.append({"label": a[0], "a": _top(names[a]), "b": _top(names[b]), "how": how})

    # 1. Rules: identical compact or singular form, and defined abbreviations.
    abbrs = abbreviation_pairs(list(chunk_texts.values()))
    for label in ENTITY_TYPES:
        keys = [k for k in counts if k[0] == label]
        by_form: dict[str, tuple] = {}
        for k in keys:
            forms = set()
            for n in names[k]:
                forms.add(singular(compact(n)))
                # "Graph Convolutional Networks (GCNs)" carries both forms.
                m = re.fullmatch(r"(.+?)\s*\(([^)]+)\)", n.strip())
                if m and best_long_form(m.group(2), m.group(1)):
                    forms.add(singular(compact(m.group(1))))
                    forms.add(singular(compact(m.group(2))))
            for form in forms:
                if form in by_form:
                    merge(by_form[form], k, "variant")
                else:
                    by_form[form] = k
        for abbr, long_form in abbrs:
            a, b = by_form.get(abbr), by_form.get(singular(long_form))
            if a and b:
                merge(a, b, "abbreviation")

    # 2-3. Embedding candidates, confirmed by the LLM.
    if embed is not None and llm is not None:
        structured = None
        for label in ENTITY_TYPES:
            groups = sorted({uf.find(k) for k in counts if k[0] == label})
            if len(groups) < 2:
                continue
            reps = {g: _top(_group_names(g, uf, names)) for g in groups}
            vectors = dict(zip(groups, embed([reps[g] for g in groups]), strict=True))
            candidates = []
            for i, g in enumerate(groups):
                scored = sorted(
                    ((_cosine(vectors[g], vectors[h]), h) for h in groups[i + 1 :]),
                    reverse=True,
                )
                candidates += [(s, g, h) for s, h in scored[:max_candidates] if s >= threshold]
            for _score, g, h in sorted(candidates, reverse=True):
                if uf.find(g) == uf.find(h):
                    continue
                a, b = sorted([reps[g], reps[h]])
                if is_family_variant(a, b):
                    stats["family_rejected"] += 1
                    continue
                cache_key = f"{label}|{a}|{b}"
                if cache_key not in decision_cache:
                    stats["llm_calls"] += 1
                    if structured is None:
                        structured = llm().with_structured_output(_Decision, method="json_schema")
                    decision = structured.invoke(
                        [
                            ("system", DECIDE_PROMPT.format(label=label)),
                            (
                                "human",
                                f"A: {a}\nContext: {_context(a, contexts[g] + contexts[h])}\n\n"
                                f"B: {b}\nContext: {_context(b, contexts[g] + contexts[h])}",
                            ),
                        ]
                    )
                    decision_cache[cache_key] = decision.same
                if decision_cache[cache_key]:
                    merge(g, h, "llm")
                else:
                    stats["llm_rejected"] += 1

    # Canonical name: the most mentioned surface form in the group.
    mapping: dict[tuple[str, str], Canonical] = {}
    groups: dict[tuple, list] = {}
    for k in counts:
        groups.setdefault(uf.find(k), []).append(k)
    for members in groups.values():
        all_names = Counter()
        for k in members:
            all_names.update(names[k])
        canonical_name = _top(all_names)
        label = members[0][0]
        canon = Canonical(label, entity_id(canonical_name), canonical_name, sorted(all_names))
        for k in members:
            mapping[k] = canon
    stats["mentions"] = len(counts)
    stats["entities"] = len(groups)
    return Resolution(mapping, dict(stats), merges)


def _top(names: Counter) -> str:
    # Most mentions first; ties go to the shorter name, then alphabetical.
    return sorted(names.items(), key=lambda kv: (-kv[1], len(kv[0]), kv[0]))[0][0]


def _group_names(root, uf: _UnionFind, names: dict) -> Counter:
    total = Counter()
    for k, c in names.items():
        if uf.find(k) == root:
            total.update(c)
    return total


def identity(extractions: list[ChunkExtraction]) -> Resolution:
    """No resolution: every mention ID is its own entity."""
    names: dict[tuple[str, str], Counter] = {}
    for x in extractions:
        for e in x.entities:
            names.setdefault((e.label, e.id), Counter())[e.name] += 1
    mapping = {k: Canonical(k[0], k[1], _top(c), sorted(c)) for k, c in names.items()}
    return Resolution(mapping, {"mentions": len(mapping), "entities": len(mapping)})


def apply(extraction: ChunkExtraction, resolution: Resolution) -> ChunkExtraction:
    """Rewrite one chunk's entities and relations to canonical IDs."""

    def canon(e: Entity) -> Entity:
        if e.label not in ENTITY_TYPES:
            return e  # the paper itself
        c = resolution.mapping[(e.label, e.id)]
        return Entity(c.label, c.id, c.name)

    entities = {(c.label, c.id): c for c in (canon(e) for e in extraction.entities)}
    relations = {}
    for r in extraction.relations:
        s, t = canon(r.source), canon(r.target)
        if (s.label, s.id) == (t.label, t.id):
            continue  # merging can turn an edge into a self-loop
        relations[(r.type, s.label, s.id, t.label, t.id)] = Relation(r.type, s, t)
    return ChunkExtraction(
        extraction.chunk_id,
        list(entities.values()),
        list(relations.values()),
        extraction.dropped,
        extraction.skipped,
    )
