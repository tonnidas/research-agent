"""Question answering over retrieved chunks, with citations or a refusal."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field

from langchain_core.language_models import BaseChatModel

from .db import ChunkHit, GraphStore
from .models import Embedder
from .retrieval.evidence import check_citations, format_evidence, pages
from .retrieval.vector import vector_search

NOT_SUPPORTED = "NOT_SUPPORTED"

SYSTEM_PROMPT = f"""You answer questions about research papers using only the numbered \
passages provided.

Rules:
- End every sentence that states a fact with the numbers of the passages that support it, \
for example [2] or [1][3]. Use only the numbers given.
- Use no outside knowledge. Do not guess.
- If the passages do not contain the answer, reply with exactly {NOT_SUPPORTED} and nothing else.
- Be concise: a few sentences, or a short list when the question asks for several items."""


@dataclass
class Citation:
    number: int
    chunk_id: str
    paper_id: str
    paper_title: str
    section_title: str
    pages: str
    text: str


@dataclass
class AnswerResult:
    question: str
    strategy: str
    answer: str
    refused: bool
    citations: list[Citation]
    retrieved: list[ChunkHit]
    warnings: list[str] = field(default_factory=list)
    trace: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def generate_answer(question: str, hits: list[ChunkHit], llm: BaseChatModel) -> dict:
    """Ask the LLM to answer from the hits. Returns answer text, refusal flag, usage."""
    if not hits:
        return {"text": "", "refused": True, "usage": {}}
    message = llm.invoke(
        [
            ("system", SYSTEM_PROMPT),
            ("human", f"Passages:\n\n{format_evidence(hits)}\n\nQuestion: {question}"),
        ]
    )
    text = message.content if isinstance(message.content, str) else str(message.content)
    refused = text.strip().strip(".").upper() == NOT_SUPPORTED
    return {"text": text.strip(), "refused": refused, "usage": message.usage_metadata or {}}


def ask(
    question: str,
    *,
    store: GraphStore,
    emb: Embedder,
    llm: BaseChatModel,
    llm_id: str,
    top_k: int,
    strategy: str = "vector",
) -> AnswerResult:
    t0 = time.perf_counter()
    hits = vector_search(store, emb, question, top_k)
    t1 = time.perf_counter()
    generated = generate_answer(question, hits, llm)
    t2 = time.perf_counter()

    trace = {
        "retrieval": {
            "strategy": "vector",
            "top_k": top_k,
            "embedding_model": emb.id,
            "hits": [{"chunk_id": h.id, "score": round(h.score, 4)} for h in hits],
        },
        "llm": {"model": llm_id, "usage": generated["usage"]},
        "seconds": {"retrieval": round(t1 - t0, 2), "answer": round(t2 - t1, 2)},
    }
    if strategy != "vector":
        trace["note"] = f"strategy '{strategy}' falls back to vector until it is implemented"

    if generated["refused"]:
        return AnswerResult(question, strategy, "", True, [], hits, trace=trace)

    check = check_citations(generated["text"], len(hits))
    warnings = []
    if check.invalid:
        warnings.append(f"removed citations to passages that do not exist: {check.invalid}")
    if not check.cited:
        warnings.append("the answer cites no passages")
    elif check.uncited_sentences:
        warnings.append(f"{len(check.uncited_sentences)} sentence(s) have no citation")
    citations = [
        Citation(
            number=n,
            chunk_id=hits[n - 1].id,
            paper_id=hits[n - 1].paper_id,
            paper_title=hits[n - 1].paper_title,
            section_title=hits[n - 1].section_title,
            pages=pages(hits[n - 1]),
            text=hits[n - 1].text,
        )
        for n in sorted(check.cited)
    ]
    return AnswerResult(question, strategy, check.answer, False, citations, hits, warnings, trace)
