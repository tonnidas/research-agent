from pathlib import Path

import pymupdf
import pytest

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

from research_agent.db import ChunkHit, EmbeddingMeta  # noqa: E402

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

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def close(self):
        pass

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
        self.papers[paper["id"]] = paper
        self.chunks[paper["id"]] = list(zip(chunks, vectors, strict=True))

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


class FakeMessage:
    def __init__(self, content):
        self.content = content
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
