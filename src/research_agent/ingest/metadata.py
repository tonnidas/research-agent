"""Paper metadata from OpenAlex: authors, institutions, venue, and references."""

from __future__ import annotations

import difflib
import re
import time
from dataclasses import asdict, dataclass, field
from urllib.parse import quote

import httpx

from .parse import ARXIV_ID_RE, ParsedPaper

# Bump when parsing of OpenAlex works changes. Cached raw responses are re-parsed.
METADATA_VERSION = 2

OPENALEX_URL = "https://api.openalex.org"
SELECT = "id,doi,title,publication_year,primary_location,authorships,referenced_works"
# A title search result is accepted only if it is this similar to the parsed title.
MIN_TITLE_SIMILARITY = 0.9
RETRIES = 3


class MetadataError(Exception):
    pass


@dataclass
class Institution:
    id: str
    name: str
    country: str | None


@dataclass
class Author:
    id: str
    name: str
    orcid: str | None
    position: int
    institutions: list[Institution] = field(default_factory=list)


@dataclass
class PaperMetadata:
    openalex_id: str
    doi: str | None
    title: str
    year: int | None
    venue: str | None
    authors: list[Author]
    referenced_works: list[str]
    matched_by: str  # "arxiv_doi" or "title_search"

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> PaperMetadata:
        authors = [
            Author(**{**a, "institutions": [Institution(**i) for i in a["institutions"]]})
            for a in d["authors"]
        ]
        return cls(**{**d, "authors": authors})


def _short_id(url: str | None) -> str | None:
    return url.rsplit("/", 1)[-1] if url else None


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def normalize_title(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def title_similarity(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, normalize_title(a), normalize_title(b)).ratio()


def display_name(name: str) -> str:
    """Unlinked OpenAlex authors come as "Last, First"; show them as "First Last"."""
    if name.count(",") == 1:
        last, first = (part.strip() for part in name.split(","))
        if last and first:
            return f"{first} {last}"
    return name


def parse_work(work: dict, matched_by: str) -> PaperMetadata:
    authors = []
    for pos, authorship in enumerate(work.get("authorships") or []):
        a = authorship.get("author") or {}
        name = display_name(a.get("display_name") or authorship.get("raw_author_name") or "Unknown")
        # Some authorships are not linked to an OpenAlex author; key them by name.
        author_id = _short_id(a.get("id")) or f"unlinked:{_slug(name)}"
        institutions = [
            Institution(_short_id(i["id"]), i.get("display_name") or "", i.get("country_code"))
            for i in authorship.get("institutions") or []
            if i.get("id")
        ]
        authors.append(Author(author_id, name, a.get("orcid"), pos, institutions))
    source = (work.get("primary_location") or {}).get("source") or {}
    return PaperMetadata(
        openalex_id=_short_id(work["id"]),
        doi=work.get("doi"),
        title=work.get("title") or "",
        year=work.get("publication_year"),
        venue=source.get("display_name"),
        authors=authors,
        referenced_works=[_short_id(w) for w in work.get("referenced_works") or []],
        matched_by=matched_by,
    )


class OpenAlexClient:
    def __init__(self, mailto: str | None = None, client: httpx.Client | None = None):
        self._mailto = mailto
        self._client = client or httpx.Client(
            timeout=30, headers={"User-Agent": "research_agent/0.0.1"}
        )

    def close(self) -> None:
        self._client.close()

    def _get(self, path: str, params: dict) -> dict | None:
        params = {**params, "select": SELECT}
        if self._mailto:
            params["mailto"] = self._mailto  # OpenAlex "polite pool"
        last_error = None
        for attempt in range(RETRIES):
            try:
                response = self._client.get(f"{OPENALEX_URL}{path}", params=params)
            except httpx.HTTPError as e:
                last_error = e
            else:
                if response.status_code == 404:
                    return None
                if response.status_code < 400:
                    return response.json()
                if response.status_code not in (429, 500, 502, 503, 504):
                    raise MetadataError(f"OpenAlex returned {response.status_code} for {path}")
                last_error = MetadataError(f"OpenAlex returned {response.status_code}")
            time.sleep(2**attempt)
        raise MetadataError(f"OpenAlex unavailable: {last_error}")

    def find_work(self, paper: ParsedPaper) -> tuple[dict, str] | None:
        """The raw OpenAlex work for a paper and how it was matched, or None."""
        if ARXIV_ID_RE.fullmatch(paper.paper_id):
            work = self._get(f"/works/doi:{quote('10.48550/arXiv.' + paper.paper_id)}", {})
            if work:
                return work, "arxiv_doi"
        if not paper.title:
            return None
        found = self._get("/works", {"search": paper.title, "per-page": 5})
        for work in (found or {}).get("results", []):
            if title_similarity(work.get("title") or "", paper.title) >= MIN_TITLE_SIMILARITY:
                return work, "title_search"
        return None

    def lookup(self, paper: ParsedPaper) -> PaperMetadata | None:
        found = self.find_work(paper)
        return parse_work(*found) if found else None


def references_text(paper: ParsedPaper) -> str:
    return " ".join(p.text for s in paper.sections if s.kind == "references" for p in s.paragraphs)


def find_citations(papers: dict[str, dict]) -> set[tuple[str, str, str]]:
    """Citation edges between corpus papers as (citing, cited, how_found).

    papers maps paper_id to {"openalex_id", "referenced_works", "title", "references_text"}.
    OpenAlex often links a reference to a different version of a paper (preprint vs.
    proceedings), so a title match inside the reference list is used as well.
    """
    by_openalex = {p["openalex_id"]: pid for pid, p in papers.items() if p.get("openalex_id")}
    edges = set()
    for pid, p in papers.items():
        for work in p.get("referenced_works") or []:
            cited = by_openalex.get(work)
            if cited and cited != pid:
                edges.add((pid, cited, "openalex"))
        refs = f" {normalize_title(p.get('references_text') or '')} "
        for other_id, other in papers.items():
            title = normalize_title(other.get("title") or "")
            # Very short titles match too much unrelated text.
            if other_id != pid and len(title.split()) >= 3 and f" {title} " in refs:
                edges.add((pid, other_id, "reference_title"))
    return edges
