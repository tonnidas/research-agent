"""Section-aware chunking with a token target, overlap, and page ranges."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass

from .parse import ParsedPaper

# Bump when chunking output changes, so cached results are rebuilt.
CHUNKER_VERSION = 1

# Sections never chunked. References are kept in the parse cache for CITES matching.
SKIPPED_KINDS = frozenset({"references"})

_TOKEN_RE = re.compile(r"\w+|[^\w\s]")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\[])")


def count_tokens(text: str) -> int:
    """Approximate token count: words plus punctuation marks.

    Close enough to subword tokenizers for sizing chunks, and needs no model files.
    """
    return len(_TOKEN_RE.findall(text))


@dataclass
class Chunk:
    id: str
    paper_id: str
    section_index: int
    section_title: str
    section_kind: str
    chunk_index: int
    text: str
    page_start: int
    page_end: int
    token_count: int

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class _Unit:
    text: str
    page: int
    tokens: int
    starts_paragraph: bool


def _split_long(text: str, max_tokens: int) -> list[str]:
    pieces, current, current_tokens = [], [], 0
    for word in text.split():
        t = count_tokens(word)
        if current and current_tokens + t > max_tokens:
            pieces.append(" ".join(current))
            current, current_tokens = [], 0
        current.append(word)
        current_tokens += t
    if current:
        pieces.append(" ".join(current))
    return pieces


def _units(paragraphs, target: int) -> list[_Unit]:
    units = []
    for para in paragraphs:
        first = True
        for sentence in _SENTENCE_SPLIT_RE.split(para.text):
            sentence = sentence.strip()
            if not sentence:
                continue
            for piece in _split_long(sentence, target):
                units.append(_Unit(piece, para.page, count_tokens(piece), first))
                first = False
    return units


def _render(units: list[_Unit]) -> str:
    out = ""
    for i, u in enumerate(units):
        if i == 0:
            out = u.text
        elif u.starts_paragraph:
            out += "\n\n" + u.text
        else:
            out += " " + u.text
    return out


def _pack(units: list[_Unit], target: int, overlap: int) -> list[list[_Unit]]:
    groups: list[list[_Unit]] = []
    current: list[_Unit] = []
    current_tokens = 0
    fresh = 0  # units in current that were not carried over as overlap
    for u in units:
        if fresh and current_tokens + u.tokens > target:
            groups.append(current)
            carried, carried_tokens = [], 0
            for prev in reversed(current):
                if carried_tokens + prev.tokens > overlap:
                    break
                carried.insert(0, prev)
                carried_tokens += prev.tokens
            current, current_tokens, fresh = carried, carried_tokens, 0
        current.append(u)
        current_tokens += u.tokens
        fresh += 1
    if fresh:
        groups.append(current)
    return groups


def chunk_paper(paper: ParsedPaper, target_tokens: int, overlap_tokens: int) -> list[Chunk]:
    if overlap_tokens >= target_tokens:
        raise ValueError("overlap_tokens must be smaller than target_tokens")
    chunks = []
    for section in paper.sections:
        if section.kind in SKIPPED_KINDS or not section.paragraphs:
            continue
        units = _units(section.paragraphs, target_tokens)
        for i, group in enumerate(_pack(units, target_tokens, overlap_tokens)):
            text = _render(group)
            chunks.append(
                Chunk(
                    id=f"{paper.paper_id}:{section.index}:{i}",
                    paper_id=paper.paper_id,
                    section_index=section.index,
                    section_title=section.title,
                    section_kind=section.kind,
                    chunk_index=i,
                    text=text,
                    page_start=min(u.page for u in group),
                    page_end=max(u.page for u in group),
                    token_count=count_tokens(text),
                )
            )
    return chunks
