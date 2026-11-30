"""What a strategy retrieved, numbered evidence for the answer prompt, and citation parsing."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from ..core.db import ChunkHit

# Matches [3] and [1, 3].
CITATION_RE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")
# Bracketed labels used as if they were citations, e.g. [Graph facts]. Markdown
# links, [text](url), are left alone.
_NON_PASSAGE_RE = re.compile(r"\s*\[([^\[\]\d][^\[\]]{0,40})\](?!\()")


@dataclass
class Retrieved:
    """What a strategy found: the passages for the answer step, and its trace."""

    hits: list[ChunkHit]
    facts: list[str] = field(default_factory=list)  # graph facts for the answer prompt
    paths: list[str] = field(default_factory=list)  # graph paths, for the result
    retrieval: dict = field(default_factory=dict)  # trace["retrieval"]
    agent: dict | None = None  # trace["agent"]: the adaptive strategy's own LLM use


def pages(hit: ChunkHit) -> str:
    if hit.page_start == hit.page_end:
        return f"p. {hit.page_start}"
    return f"pp. {hit.page_start}-{hit.page_end}"


def format_evidence(hits: list[ChunkHit]) -> str:
    blocks = []
    for n, h in enumerate(hits, start=1):
        blocks.append(f"[{n}] {h.paper_title} | {h.section_title} | {pages(h)}\n{h.text}")
    return "\n\n".join(blocks)


@dataclass
class CitationCheck:
    answer: str  # with invalid citation markers removed
    cited: list[int]  # valid passage numbers, in order of first use
    invalid: list[int]  # numbers outside 1..n
    uncited_sentences: list[str]
    non_passage: list[str]  # removed markers that cite no passage, e.g. "[Graph facts]"


def check_citations(answer: str, num_passages: int) -> CitationCheck:
    cited: list[int] = []
    invalid: list[int] = []

    def keep_valid(match: re.Match) -> str:
        numbers = [int(x) for x in re.split(r"\s*,\s*", match.group(1))]
        good = [n for n in numbers if 1 <= n <= num_passages]
        invalid.extend(n for n in numbers if n not in good)
        for n in good:
            if n not in cited:
                cited.append(n)
        return "".join(f"[{n}]" for n in good)

    non_passage = [f"[{m}]" for m in _NON_PASSAGE_RE.findall(answer)]
    cleaned = _NON_PASSAGE_RE.sub("", answer)
    cleaned = CITATION_RE.sub(keep_valid, cleaned).strip()
    uncited = [
        s
        for s in _SENTENCE_RE.split(cleaned)
        if s.strip() and len(s.split()) > 3 and not CITATION_RE.search(s)
    ]
    return CitationCheck(cleaned, cited, invalid, uncited, non_passage)
