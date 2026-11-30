"""Question answering over retrieved chunks, with citations or a refusal."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field

from langchain_core.language_models import BaseChatModel

from .db import ChunkHit, GraphStore
from .models import Embedder
from .retrieval.agent_pipeline import pipeline_retrieve
from .retrieval.evidence import check_citations, format_evidence, pages
from .retrieval.graph import graph_retrieve, render_facts
from .retrieval.hybrid import rrf
from .retrieval.search import Search

NOT_SUPPORTED = "NOT_SUPPORTED"
# A refused answer, as the chat agent sees it in the conversation.
REFUSED_REPLY = "The corpus does not support an answer."

SYSTEM_PROMPT = f"""You answer questions about research papers using only the numbered \
passages provided.

Rules:
- End every sentence that states a fact with the numbers of the passages that support it, \
for example [2] or [1][3]. Use only the numbers given.
- Use no outside knowledge. Do not guess.
- Each passage starts with its paper's title. A passage from one paper may describe \
another paper's method, for example as a baseline. Attribute a result to a method's own \
paper only when the passage is from that paper; otherwise say which paper reports it.
- Graph facts, when given, are relationships extracted from the passages, with the numbers \
of the passages that state them. Use them to connect information across papers, but cite \
the passages, and only if a passage supports the sentence.
- If the passages do not contain the answer, reply with exactly {NOT_SUPPORTED} and nothing else.
- Start directly with the answer; do not mention the passages or how you answered.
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
    graph_paths: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> AnswerResult:
        """The inverse of to_dict, for answers saved in the chat history."""
        return cls(
            question=d["question"],
            strategy=d["strategy"],
            answer=d["answer"],
            refused=d["refused"],
            citations=[Citation(**c) for c in d["citations"]],
            retrieved=[ChunkHit(**h) for h in d["retrieved"]],
            warnings=d.get("warnings", []),
            trace=d.get("trace", {}),
            graph_paths=d.get("graph_paths", []),
        )


def generate_answer(
    question: str, hits: list[ChunkHit], llm: BaseChatModel, facts: list[str] | None = None
) -> dict:
    """Ask the LLM to answer from the hits. Returns answer text, refusal flag, usage."""
    if not hits:
        return {"text": "", "refused": True, "usage": {}}
    graph = ""
    if facts:
        graph = "Graph facts:\n" + "\n".join(f"- {f}" for f in facts) + "\n\n"
    message = llm.invoke(
        [
            ("system", SYSTEM_PROMPT),
            (
                "human",
                f"{graph}Passages:\n\n{format_evidence(hits)}\n\nQuestion: {question}",
            ),
        ]
    )
    text = message.text  # text blocks only: some models also return reasoning blocks
    # Some models add an explanation after the marker; the first word decides.
    words = text.split()
    refused = bool(words) and words[0].strip(".:,").upper() == NOT_SUPPORTED
    return {"text": text.strip(), "refused": refused, "usage": message.usage_metadata or {}}


@dataclass
class Retrieved:
    """What a strategy found: the passages for the answer step, and its trace."""

    hits: list[ChunkHit]
    facts: list[str] = field(default_factory=list)  # graph facts for the answer prompt
    paths: list[str] = field(default_factory=list)  # graph paths, for the result
    retrieval: dict = field(default_factory=dict)  # trace["retrieval"]
    agent: dict | None = None  # trace["agent"]: agent_pipeline's own LLM use


def _vector(question, store, emb, top_k, search) -> Retrieved:
    hits = search.rank(question, search.passages(store, emb, question, search.pool(top_k)), top_k)
    return Retrieved(
        hits,
        retrieval={
            "strategy": "vector",
            "top_k": top_k,
            "embedding_model": emb.id,
            "search": search.describe(),
            "hits": [{"chunk_id": h.id, "score": round(h.score, 4)} for h in hits],
        },
    )


def _graph(question, store, emb, top_k, search, agent_llm, hybrid: bool) -> Retrieved:
    """graph: graph search alone. hybrid: graph and passage search, merged by RRF."""
    pool = search.pool(top_k)
    # Without a reranker, hybrid draws twice as many candidates per side before fusing.
    if hybrid and search.reranker is None:
        pool = top_k * 2
    g = graph_retrieve(store, question, pool, agent_llm)
    ranks = None
    if hybrid:
        fused, ranks = rrf(
            {"vector": search.passages(store, emb, question, pool), "graph": g.hits}, pool
        )
        hits = search.rank(question, fused, top_k)
        ranks = {h.id: ranks[h.id] for h in hits}
    else:
        hits = search.rank(question, g.hits, top_k)
    facts = render_facts(g.facts, hits)
    retrieval = {
        "strategy": "hybrid" if hybrid else "graph",
        "top_k": top_k,
        "linked_entities": [f"{x.label}:{x.name}" for x in g.linked],
        "paths": g.paths,
        "facts": facts,
        "cypher": g.cypher,
        "note": g.note,
        "hits": [h.id for h in hits],
        "search": search.describe(),
    }
    if ranks is not None:
        retrieval["fusion"] = ranks
        retrieval["embedding_model"] = emb.id
    return Retrieved(hits, facts, g.paths, retrieval)


def _pipeline(question, store, emb, top_k, search, agent_llm) -> Retrieved:
    if agent_llm is None:
        raise ValueError("agent_pipeline needs the agent model")
    p = pipeline_retrieve(
        question, store=store, emb=emb, agent_llm=agent_llm, top_k=top_k, search=search
    )
    # Even when the evidence check never passed, the answer model gets the best
    # passages: it answers what they support or replies NOT_SUPPORTED.
    agent = {"tokens": p.tokens, "evidence_enough": p.enough}
    return Retrieved(p.hits, p.facts, p.paths, p.retrieval, agent)


def _lightrag(question, store, top_k, lightrag) -> Retrieved:
    # lightrag is a retrieval.lightrag.LightRAGIndex.
    if lightrag is None:
        raise ValueError("the lightrag strategy needs the LightRAG index")
    hits, retrieval = lightrag.retrieve(store, question, top_k)
    return Retrieved(hits, retrieval=retrieval)


def ask(
    question: str,
    *,
    store: GraphStore,
    emb: Embedder,
    llm: BaseChatModel,
    llm_id: str,
    top_k: int,
    strategy: str = "vector",
    agent_llm: BaseChatModel | None = None,
    search: Search | None = None,
    lightrag=None,
) -> AnswerResult:
    """Retrieve with the given strategy, then the same answer and citation check for all.

    agent_llm is the agent role's model: it writes Text2Cypher queries for the graph
    strategies and runs agent_pipeline. Without it, graph retrieval uses templates only.
    search sets keyword search and reranking (default: keyword on, no reranker).
    """
    search = search or Search()
    t0 = time.perf_counter()
    if strategy == "vector":
        r = _vector(question, store, emb, top_k, search)
    elif strategy in ("graph", "hybrid"):
        r = _graph(question, store, emb, top_k, search, agent_llm, strategy == "hybrid")
    elif strategy == "agent_pipeline":
        r = _pipeline(question, store, emb, top_k, search, agent_llm)
    elif strategy == "lightrag":
        r = _lightrag(question, store, top_k, lightrag)
    else:
        raise ValueError(f"unknown strategy {strategy!r}")
    t1 = time.perf_counter()
    generated = generate_answer(question, r.hits, llm, r.facts)
    trace = {"retrieval": r.retrieval}
    if r.agent is not None:
        trace["agent"] = r.agent
    trace["llm"] = {"model": llm_id, "usage": generated["usage"]}
    trace["seconds"] = {
        "retrieval": round(t1 - t0, 2),
        "answer": round(time.perf_counter() - t1, 2),
    }
    return finalize(question, strategy, r.hits, generated, trace, r.paths)


def finalize(
    question: str,
    strategy: str,
    hits: list[ChunkHit],
    generated: dict,
    trace: dict,
    paths: list[str],
) -> AnswerResult:
    """Turn a generated answer into a result: refusal, or cleaned answer and citations."""
    if generated["refused"]:
        return AnswerResult(question, strategy, "", True, [], hits, trace=trace, graph_paths=paths)

    check = check_citations(generated["text"], len(hits))
    warnings = []
    if check.invalid:
        warnings.append(f"removed citations to passages that do not exist: {check.invalid}")
    if check.non_passage:
        labels = ", ".join(sorted(set(check.non_passage)))
        warnings.append(
            f"removed {len(check.non_passage)} citation(s) that name no passage: {labels}"
        )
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
    return AnswerResult(
        question, strategy, check.answer, False, citations, hits, warnings, trace, paths
    )
