from pathlib import Path

import pymupdf
import pytest

from research_agent.core.config import Config, ModelRef, Models
from research_agent.ingest.extract import _Extraction
from research_agent.ingest.resolve import _Decision


def _local(model: str, **params) -> ModelRef:
    return ModelRef(
        provider="ollama", model=model, params={"temperature": 0, "reasoning": False, **params}
    )


def make_config(**sections) -> Config:
    """A Config with local test models; config.yaml has no defaults for models."""
    models = Models(
        answer=_local("gemma4:12b-mlx"),
        agent=_local("gemma4:12b-mlx"),
        extractor=_local("gemma4:12b-mlx", num_predict=2048),
        judge=_local("gemma4:12b-mlx"),
        embeddings=ModelRef(provider="ollama", model="nomic-embed-text"),
    )
    return Config(models=models, **sections)


# The same models as YAML, for tests that write a config.yaml.
MODELS_YAML = """models:
  answer: {provider: ollama, model: gemma4:12b-mlx}
  agent: {provider: ollama, model: gemma4:12b-mlx}
  extractor: {provider: ollama, model: gemma4:12b-mlx}
  judge: {provider: ollama, model: gemma4:12b-mlx}
  embeddings: {provider: ollama, model: nomic-embed-text}
"""

LOREM = (
    "Graph contrastive learning maximizes agreement between two augmented views of a graph. "
    "We study how augmentations affect node representations on citation networks. "
    "Our method removes edges and masks node features to create the two views. "
)


def make_pdf(path: Path, pages: list[list[tuple[str, float]]]) -> Path:
    """Write a PDF where each page is a list of (text, font size) blocks."""
    doc = pymupdf.open()
    for blocks in pages:
        page = doc.new_page(width=612, height=792)
        y = 72.0
        for text, size in blocks:
            height = 14 * size if size <= 10 else 2.2 * size
            rect = pymupdf.Rect(72, y, 540, y + height)
            page.insert_textbox(rect, text, fontsize=size, fontname="helv")
            y += height + 12
    doc.save(path)
    doc.close()
    return path


def paper_pages(paragraph: str = LOREM) -> list[list[tuple[str, float]]]:
    return [
        [
            ("A Study of Graph Views", 17),
            ("Jane Doe, Example University", 10),
            ("Abstract", 12),
            (paragraph, 10),
            ("1 Introduction", 12),
            (paragraph * 2, 10),
        ],
        [
            ("2 Method", 12),
            (paragraph * 3, 10),
            ("2.1 Augmentations", 10),
            (paragraph, 10),
        ],
        [
            ("3 Experiments", 12),
            (paragraph * 2, 10),
            ("References", 12),
            ("[1] A. Author. A paper about graphs. 2020.", 10),
        ],
    ]


@pytest.fixture
def sample_pdf(tmp_path) -> Path:
    return make_pdf(tmp_path / "2010.13902v3.pdf", paper_pages())


# Fakes for Neo4j, embeddings, and chat models ---------------------------------

import hashlib  # noqa: E402
import math  # noqa: E402

from research_agent.core.db import ChunkHit, EmbeddingMeta  # noqa: E402

FAKE_DIM = 16


class FakeEmbedder:
    def __init__(self, id_: str = "fake/embedder", dim: int = FAKE_DIM):
        self.id = id_
        self._dim = dim
        self.document_calls = 0

    def _vec(self, text: str) -> list[float]:
        v = [0.0] * self._dim
        for word in text.lower().split():
            v[int(hashlib.md5(word.encode()).hexdigest(), 16) % self._dim] += 1.0
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]

    def embed_documents(self, texts):
        self.document_calls += 1
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)

    def dimension(self):
        return self._dim


class FakeStore:
    def __init__(self):
        self.meta: EmbeddingMeta | None = None
        self.papers: dict[str, dict] = {}
        self.chunks: dict[str, list[tuple[dict, list[float]]]] = {}
        self.dropped = 0
        self.metadata: dict[str, dict] = {}
        self.citations: list = []
        self.extractions: dict[str, list[dict]] = {}
        self.entity_rows: dict[str, dict] = {}
        self.extract_fps: dict[str, str] = {}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def close(self):
        pass

    def delete_paper(self, paper_id):
        for d in (self.papers, self.chunks, self.metadata, self.extractions, self.extract_fps):
            d.pop(paper_id, None)
        self.citations = [c for c in self.citations if paper_id not in c[:2]]
        self.deleted = getattr(self, "deleted", []) + [paper_id]

    def embedding_meta(self):
        return self.meta

    def ensure_schema(self, meta):
        self.meta = meta

    def drop_embeddings(self):
        self.dropped += 1
        self.chunks.clear()
        self.meta = None

    def await_index(self, timeout_s=300):
        pass

    def paper_chunk_count(self, paper_id):
        return len(self.chunks.get(paper_id, []))

    def replace_paper_chunks(self, paper, chunks, vectors):
        self.extract_fps.pop(paper["id"], None)
        self.papers[paper["id"]] = paper
        self.chunks[paper["id"]] = list(zip(chunks, vectors, strict=True))

    # Metadata
    def paper_metadata_status(self, paper_id):
        return self.metadata.get(paper_id, {}).get("status")

    def write_metadata(self, paper_id, meta):
        self.metadata[paper_id] = {"status": "found" if meta else "not_found", "meta": meta}

    def set_citations(self, edges):
        self.citations = list(edges)

    def graph_counts(self):
        found = [m["meta"] for m in self.metadata.values() if m["meta"]]
        researchers = {a["id"] for m in found for a in m["authors"]}
        return {
            "papers": len(self.papers),
            "researchers": len(researchers),
            "institutions": len(
                {i["id"] for m in found for a in m["authors"] for i in a["institutions"]}
            ),
            "chunks": sum(len(v) for v in self.chunks.values()),
            "authored": sum(len(m["authors"]) for m in found),
            "cites": len({(a, b) for a, b, _ in self.citations}),
        }

    # Extraction
    def paper_extract_fp(self, paper_id):
        return self.extract_fps.get(paper_id)

    def write_extraction(self, paper_id, extractions, extracted_by, fingerprint, aliases=None):
        self.extractions[paper_id] = extractions
        self.extracted_by = {**getattr(self, "extracted_by", {}), **extracted_by}
        self.extract_fps[paper_id] = fingerprint
        self.writes = getattr(self, "writes", 0) + 1
        for x in extractions:
            for e in x["entities"]:
                key = f"{e['label']}|{e['id']}"
                self.entity_rows[key] = {
                    "label": e["label"],
                    "id": e["id"],
                    "name": e["name"],
                    "aliases": (aliases or {}).get(key, [e["name"]]),
                }

    def entities(self):
        used = {
            f"{e['label']}|{e['id']}"
            for xs in self.extractions.values()
            for x in xs
            for e in x["entities"]
        }
        return [v for k, v in self.entity_rows.items() if k in used]

    def extraction_rows(self):
        rows = []
        for pid, items in self.extractions.items():
            for x in items:
                for r in x["relations"]:
                    rows.append(
                        {
                            "paper_id": pid,
                            "type": r["type"],
                            "source": r["source"]["id"]
                            if r["source"]["label"] == "Paper"
                            else r["source"]["name"],
                            "target": r["target"]["name"],
                            "target_aliases": [r["target"]["name"]],
                            "chunks": [x["chunk_id"]],
                        }
                    )
        return rows

    def extracted_edges(self):
        seen, out = set(), []
        for r in self.extraction_rows():
            key = (r["paper_id"], r["type"], r["source"], r["target"])
            if key not in seen:
                seen.add(key)
                out.append({k: v for k, v in r.items() if k != "chunks"})
        return out

    def vector_search(self, vector, k):
        scored = []
        for pid, rows in self.chunks.items():
            for chunk, vec in rows:
                score = sum(a * b for a, b in zip(vector, vec, strict=True))
                scored.append(
                    ChunkHit(
                        id=chunk["id"],
                        text=chunk["text"],
                        paper_id=pid,
                        paper_title=self.papers[pid]["title"],
                        section_title=chunk["section_title"],
                        section_kind=chunk["section_kind"],
                        page_start=chunk["page_start"],
                        page_end=chunk["page_end"],
                        score=score,
                    )
                )
        return sorted(scored, key=lambda h: h.score, reverse=True)[:k]

    def text_search(self, query, k):
        """Keyword stand-in: count of query words in the chunk; chunks with none are left out."""
        words = set(query.lower().split())
        scored = []
        for pid, rows in self.chunks.items():
            for chunk, _ in rows:
                score = len(words & set(chunk["text"].lower().split()))
                if score:
                    scored.append(
                        ChunkHit(
                            id=chunk["id"],
                            text=chunk["text"],
                            paper_id=pid,
                            paper_title=self.papers[pid]["title"],
                            section_title=chunk["section_title"],
                            section_kind=chunk["section_kind"],
                            page_start=chunk["page_start"],
                            page_end=chunk["page_end"],
                            score=float(score),
                        )
                    )
        return sorted(scored, key=lambda h: (-h.score, h.id))[:k]


class FakeMessage:
    def __init__(self, content):
        self.content = content
        self.text = content  # like AIMessage.text for a plain-string reply
        self.usage_metadata = {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15}


class FakeLLM:
    def __init__(self, reply: str):
        self.reply = reply
        self.calls = []

    def invoke(self, messages):
        self.calls.append(messages)
        return FakeMessage(self.reply)


@pytest.fixture
def fake_store():
    return FakeStore()


@pytest.fixture
def fake_embedder():
    return FakeEmbedder()


class FakeOpenAlex:
    """Returns one made-up author per paper; counts lookups."""

    def __init__(self, not_found: set[str] = frozenset()):
        self.lookups: list[str] = []
        self.not_found = not_found

    def find_work(self, paper):
        self.lookups.append(paper.paper_id)
        if paper.paper_id in self.not_found:
            return None
        work = {
            "id": f"https://openalex.org/W{abs(hash(paper.paper_id)) % 10**8}",
            "doi": None,
            "title": paper.title,
            "publication_year": 2020,
            "primary_location": {"source": {"display_name": "Test Venue"}},
            "authorships": [
                {
                    "author": {"id": "https://openalex.org/A1", "display_name": "Jane Doe"},
                    "institutions": [
                        {
                            "id": "https://openalex.org/I1",
                            "display_name": "Example U",
                            "country_code": "US",
                        }
                    ],
                }
            ],
            "referenced_works": [],
        }
        return work, "arxiv_doi"

    def close(self):
        pass


@pytest.fixture
def fake_openalex():
    return FakeOpenAlex()


class FakeExtractor:
    """Stands in for the extractor LLM. Returns one grounded relation per chunk plus
    one ungrounded entity and relation that validation must drop."""

    def __init__(self):
        self.calls = 0
        self.fail_after: int | None = None

    def with_structured_output(self, schema, method=None):
        if schema is _Decision:
            return _FixedDecision(self.merge_decision)
        return self

    merge_decision = False

    def invoke(self, messages):
        if self.fail_after is not None and self.calls >= self.fail_after:
            raise RuntimeError("extractor unavailable")
        self.calls += 1
        return _Extraction.model_validate(
            {
                "entities": [
                    {"name": "graph contrastive learning", "type": "Concept"},
                    {"name": "two views", "type": "Method"},
                    {"name": "Hallucinated Net", "type": "Method"},
                ],
                "relations": [
                    {"type": "PROPOSES", "source": "THIS_PAPER", "target": "two views"},
                    {"type": "USES", "source": "two views", "target": "graph contrastive learning"},
                    {"type": "PROPOSES", "source": "THIS_PAPER", "target": "Hallucinated Net"},
                ],
            }
        )


@pytest.fixture
def fake_extractor():
    return FakeExtractor()


class _FixedDecision:
    def __init__(self, same):
        self.same = same
        self.calls = 0

    def invoke(self, messages):
        self.calls += 1
        return _Decision(same=self.same)
