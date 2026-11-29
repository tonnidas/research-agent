"""PDF parsing: text with page numbers, section detection, and cleanup."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

import pymupdf

# Bump when parsing output changes, so cached results are rebuilt.
PARSER_VERSION = 2

ARXIV_ID_RE = re.compile(r"(\d{4}\.\d{4,5})(v\d+)?")
NUMBERED_HEADING_RE = re.compile(r"^(?P<num>(?:\d+|[A-Z])(?:\.\d+)*)\.?\s+(?P<title>\S.*)$")

# Headings are at least this much larger than body text.
HEADING_SIZE_RATIO = 1.08
MAX_HEADING_CHARS = 80
MAX_UNNUMBERED_HEADING_WORDS = 8
# Header/footer band, as a share of page height.
EDGE_BAND = 0.08

KIND_KEYWORDS: list[tuple[str, tuple[str, ...]]] = [
    ("abstract", ("abstract",)),
    ("references", ("reference", "bibliograph")),
    (
        "back_matter",
        ("acknowledg", "broader impact", "ccs concepts", "keywords", "funding", "ethic"),
    ),
    ("appendix", ("appendix", "supplementary")),
    ("introduction", ("introduction",)),
    ("related_work", ("related work", "background", "literature")),
    ("conclusion", ("conclusion", "concluding", "discussion", "future work")),
    (
        "experiments",
        ("experiment", "evaluation", "result", "empirical", "comparison", "ablation", "analysis"),
    ),
    (
        "method",
        ("method", "approach", "proposed", "model", "architecture", "framework", "preliminar"),
    ),
]


@dataclass
class Paragraph:
    text: str
    page: int  # 1-based


@dataclass
class Section:
    index: int
    title: str
    kind: str
    page_start: int
    page_end: int
    paragraphs: list[Paragraph] = field(default_factory=list)


@dataclass
class ParsedPaper:
    paper_id: str
    file: str
    title: str
    num_pages: int
    body_font_size: float
    used_page_fallback: bool
    sections: list[Section]

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> ParsedPaper:
        sections = [
            Section(**{**s, "paragraphs": [Paragraph(**p) for p in s["paragraphs"]]})
            for s in data["sections"]
        ]
        return cls(**{**data, "sections": sections})


@dataclass
class _Block:
    page: int  # 1-based
    text: str
    size: float
    bold: bool
    y0: float
    y1: float
    page_height: float


def _join_lines(lines: list[str]) -> str:
    out = ""
    for line in lines:
        line = line.strip()
        if not line:
            continue
        if out.endswith("-") and line[:1].islower():
            out = out[:-1] + line  # re-join a word hyphenated across lines
        elif out:
            out += " " + line
        else:
            out = line
    return out


def _read_blocks(doc: pymupdf.Document) -> list[_Block]:
    blocks = []
    for pno, page in enumerate(doc, start=1):
        height = page.rect.height
        for b in page.get_text("dict")["blocks"]:
            # Skip rotated text such as the arXiv margin stamp.
            lines = [ln for ln in b.get("lines", []) if ln["dir"] == (1.0, 0.0)]
            spans = [s for ln in lines for s in ln["spans"] if s["text"].strip()]
            if not spans:
                continue
            text = _join_lines(["".join(s["text"] for s in ln["spans"]) for ln in lines])
            # NFKC turns ligatures (U+FB01 "fi") and math italics into plain letters.
            text = unicodedata.normalize("NFKC", text)
            if not text:
                continue
            blocks.append(
                _Block(
                    page=pno,
                    text=text,
                    size=round(max(s["size"] for s in spans), 1),
                    bold=all(
                        (s["flags"] & 16) or re.search(r"bold|medi|black", s["font"], re.I)
                        for s in spans
                    ),
                    y0=b["bbox"][1],
                    y1=b["bbox"][3],
                    page_height=height,
                )
            )
    return blocks


def _body_size(blocks: list[_Block]) -> float:
    weights: Counter[float] = Counter()
    for b in blocks:
        weights[b.size] += len(b.text)
    return weights.most_common(1)[0][0] if weights else 10.0


def _drop_headers_footers(blocks: list[_Block], num_pages: int) -> list[_Block]:
    def key(b: _Block) -> str:
        return re.sub(r"\d+", "#", b.text.lower())

    def in_edge(b: _Block) -> bool:
        return b.y1 < b.page_height * EDGE_BAND or b.y0 > b.page_height * (1 - EDGE_BAND)

    pages_by_key: dict[str, set[int]] = {}
    for b in blocks:
        if in_edge(b):
            pages_by_key.setdefault(key(b), set()).add(b.page)
    repeat_threshold = max(3, int(num_pages * 0.3))
    kept = []
    for b in blocks:
        if re.fullmatch(r"[\d\s]+", b.text):  # page numbers
            continue
        if in_edge(b) and len(pages_by_key.get(key(b), ())) >= repeat_threshold:
            continue
        kept.append(b)
    return kept


def _letter_ratio(text: str) -> float:
    return sum(ch.isalpha() for ch in text) / max(len(text), 1)


def heading_title(text: str, size: float, bold: bool, body_size: float) -> str | None:
    """Return the heading text if a block is a top-level section heading."""
    if len(text) > MAX_HEADING_CHARS or _letter_ratio(text) < 0.6:
        return None
    big = size >= body_size * HEADING_SIZE_RATIO
    numbered = NUMBERED_HEADING_RE.match(text)
    if numbered:
        if "." in numbered["num"]:  # subsection such as 3.1 or A.2
            return None
        if big or (bold and size >= body_size):
            return text
        return None
    words = text.split()
    if big and text[:1].isalpha() and len(words) <= MAX_UNNUMBERED_HEADING_WORDS:
        return text
    return None


def classify_section(title: str, after_references: bool) -> str:
    numbered = NUMBERED_HEADING_RE.match(title)
    name = (numbered["title"] if numbered else title).lower()
    if numbered and numbered["num"].isalpha():
        return "appendix"
    for kind, keywords in KIND_KEYWORDS:
        if any(k in name for k in keywords):
            return kind
    return "appendix" if after_references else "body"


def paper_id_for(path: Path, first_page_text: str, file_hash: str) -> str:
    m = ARXIV_ID_RE.fullmatch(path.stem)
    if m:
        return m.group(1)
    m = re.search(r"arXiv:\s*(\d{4}\.\d{4,5})", first_page_text)
    if m:
        return m.group(1)
    return f"sha256:{file_hash[:12]}"


def parse_pdf(path: Path, file_hash: str, rel_path: str) -> ParsedPaper:
    with pymupdf.open(path) as doc:
        num_pages = doc.page_count
        first_page_text = doc[0].get_text() if num_pages else ""
        raw_blocks = _read_blocks(doc)
    if not raw_blocks:
        raise ValueError("no extractable text (scanned PDF?)")

    body_size = _body_size(raw_blocks)
    first_page = [b for b in raw_blocks if b.page == 1]
    # The title is the largest text on page 1; it may wrap across several blocks.
    title_size = max((b.size for b in first_page), default=0.0)
    title_blocks = [b for b in first_page if b.size == title_size]
    title = " ".join(b.text for b in title_blocks) or path.stem
    title_ids = {id(b) for b in title_blocks}
    blocks = _drop_headers_footers(raw_blocks, num_pages)

    sections: list[Section] = []
    current = Section(0, "Front matter", "front", 1, 1)
    after_references = False
    for b in blocks:
        is_title = id(b) in title_ids
        heading = None if is_title else heading_title(b.text, b.size, b.bold, body_size)
        if heading:
            if current.paragraphs or current.kind != "front":
                sections.append(current)
            kind = classify_section(heading, after_references)
            after_references = after_references or kind == "references"
            current = Section(len(sections), heading, kind, b.page, b.page)
            continue
        current.paragraphs.append(Paragraph(b.text, b.page))
        current.page_end = b.page
    sections.append(current)

    headings_found = sum(1 for s in sections if s.kind != "front")
    used_fallback = headings_found < 2
    if used_fallback:
        sections = _page_sections(blocks)

    return ParsedPaper(
        paper_id=paper_id_for(path, first_page_text, file_hash),
        file=rel_path,
        title=title,
        num_pages=num_pages,
        body_font_size=body_size,
        used_page_fallback=used_fallback,
        sections=sections,
    )


def _page_sections(blocks: list[_Block]) -> list[Section]:
    by_page: dict[int, Section] = {}
    for b in blocks:
        if b.page not in by_page:
            by_page[b.page] = Section(len(by_page), f"Page {b.page}", "page", b.page, b.page)
        by_page[b.page].paragraphs.append(Paragraph(b.text, b.page))
    return list(by_page.values())
