"""agent_pipeline: a fixed LangGraph pipeline that plans retrieval and checks its evidence.

classify -> plan -> retrieve -> check_evidence --enough--> answer
                       ^              |
                       +-- replan ----+--still missing after MAX_REPLANS--> refuse
"""

from __future__ import annotations

import time
from typing import Literal, TypedDict

from langchain_core.language_models import BaseChatModel
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from .answer import AnswerResult, finalize, generate_answer
from .db import ChunkHit, GraphStore
from .models import Embedder
from .retrieval.evidence import format_evidence
from .retrieval.graph import Fact, graph_retrieve, render_facts
from .retrieval.hybrid import rrf
from .retrieval.search import Search

MAX_REPLANS = 2
# Extra vector queries the evidence check may ask for in one replan.
MAX_FOLLOWUP_QUERIES = 2

QuestionType = Literal["lookup", "multi_hop", "aggregation", "comparison", "open"]
Tool = Literal["vector", "graph", "hybrid"]

# Default retrieval per question type (spec section 7). The classifier may override it.
POLICY: dict[str, str] = {
    "lookup": "vector",
    "open": "vector",
    "multi_hop": "hybrid",
    "aggregation": "hybrid",
    "comparison": "comparison",
}

CLASSIFY_PROMPT = """You route questions about a corpus of research papers to a retrieval plan.

Question types:
- lookup: one fact from one paper.
- multi_hop: connects facts across steps or papers (A relates to B, B to C).
- aggregation: collects items across many papers or a whole paper (which papers, list all).
- comparison: contrasts two or more named methods, papers, or datasets.
- open: a summary or explanation.

Default retrieval: lookup and open use vector search; multi_hop and aggregation use the \
knowledge graph plus vector search; comparison searches for each compared entity.
Set override only when the default is clearly wrong for this question, and say why."""

CHECK_PROMPT = """You decide whether the numbered passages contain enough information to \
answer the question with citations. Judge only the passages, not your own knowledge.

If they are enough, set enough to true. If not, say briefly what is missing and give up to \
two short search queries that would find it. A question the corpus cannot answer at all \
(its topic is absent from the passages) is not enough."""


class _Classification(BaseModel):
    type: QuestionType
    override: Tool | None = Field(None, description="Use instead of the default, or null.")
    reason: str = Field(description="One sentence.")


class _EvidenceCheck(BaseModel):
    enough: bool
    missing: str = Field("", description="What is missing, if anything.")
    queries: list[str] = Field(default_factory=list, description="Up to two search queries.")


class AgentState(TypedDict, total=False):
    question: str
    qtype: str
    plan: str
    reason: str
    pools: dict[str, list[ChunkHit]]
    facts: list[Fact]
    paths: list[str]
    linked: list[str]
    cypher: list[str]
    hits: list[ChunkHit]
    replans: int
    enough: bool
    missing: str
    followups: list[str]
    steps: list[dict]
    tokens: int


def _structured(llm: BaseChatModel, schema, messages) -> tuple[BaseModel, int]:
    """Structured output plus the tokens it used."""
    out = llm.with_structured_output(schema, method="json_schema", include_raw=True).invoke(
        messages
    )
    if out.get("parsing_error") or out.get("parsed") is None:
        raise ValueError(f"unparseable {schema.__name__} output: {out.get('parsing_error')}")
    usage = getattr(out.get("raw"), "usage_metadata", None) or {}
    return out["parsed"], usage.get("total_tokens", 0)


def build_agent(
    *,
    store: GraphStore,
    emb: Embedder,
    agent_llm: BaseChatModel,
    top_k: int,
    search: Search | None = None,
):
    """Compile the agent graph. The answer step runs after the graph, in run_agent."""
    search = search or Search()

    def passages(query: str, k: int) -> list[ChunkHit]:
        return search.passages(store, emb, query, k)

    def step(state: AgentState, name: str, t0: float, tokens: int = 0, **detail) -> dict:
        steps = state.get("steps", []) + [
            {"step": name, "seconds": round(time.perf_counter() - t0, 2), **detail}
        ]
        return {"steps": steps, "tokens": state.get("tokens", 0) + tokens}

    def classify(state: AgentState) -> dict:
        t0 = time.perf_counter()
        c, tokens = _structured(
            agent_llm,
            _Classification,
            [("system", CLASSIFY_PROMPT), ("human", f"Question: {state['question']}")],
        )
        plan = c.override or POLICY[c.type]
        return {
            "qtype": c.type,
            "plan": plan,
            "reason": c.reason,
            **step(state, "classify", t0, tokens, type=c.type, plan=plan, reason=c.reason),
        }

    def retrieve(state: AgentState) -> dict:
        t0 = time.perf_counter()
        q, plan = state["question"], state["plan"]
        pools: dict[str, list[ChunkHit]] = {}
        facts, paths, linked, cypher = [], [], [], []
        # Without a reranker, hybrid-style plans draw twice as many candidates per list.
        pool_k = search.pool(top_k)
        if search.reranker is None and plan != "vector":
            pool_k = top_k * 2
        if plan in ("graph", "hybrid", "comparison"):
            g = graph_retrieve(store, q, pool_k, agent_llm)
            pools["graph"] = g.hits
            facts, paths = g.facts, g.paths
            linked = [f"{x.label}:{x.name}" for x in g.linked]
            if g.cypher:
                cypher.append(g.cypher)
            if plan == "comparison":
                for x in g.linked:
                    pools[f"vector:{x.name}"] = passages(f"{x.name}: {q}", pool_k)
        if plan in ("vector", "hybrid", "comparison"):
            pools["vector"] = passages(q, pool_k)
        return {
            "pools": pools,
            "facts": facts,
            "paths": paths,
            "linked": linked,
            "cypher": cypher,
            "replans": 0,
            **step(
                state,
                "retrieve",
                t0,
                plan=plan,
                lists={k: len(v) for k, v in pools.items()},
                linked_entities=linked,
            ),
        }

    def check_evidence(state: AgentState) -> dict:
        t0 = time.perf_counter()
        fused, _ = rrf(state["pools"], search.pool(top_k))
        hits = search.rank(state["question"], fused, top_k)
        if not hits:
            return {
                "hits": [],
                "enough": False,
                "missing": "no passages",
                **step(state, "check_evidence", t0, enough=False, missing="no passages"),
            }
        facts = render_facts(state.get("facts", []), hits)
        graph = "Graph facts:\n" + "\n".join(f"- {f}" for f in facts) + "\n\n" if facts else ""
        c, tokens = _structured(
            agent_llm,
            _EvidenceCheck,
            [
                ("system", CHECK_PROMPT),
                (
                    "human",
                    f"{graph}Passages:\n\n{format_evidence(hits)}\n\nQuestion: {state['question']}",
                ),
            ],
        )
        followups = [x for x in c.queries if x.strip()][:MAX_FOLLOWUP_QUERIES]
        return {
            "hits": hits,
            "enough": c.enough,
            "missing": c.missing,
            "followups": followups,
            **step(
                state,
                "check_evidence",
                t0,
                tokens,
                enough=c.enough,
                missing=c.missing,
                queries=followups,
            ),
        }

    def replan(state: AgentState) -> dict:
        t0 = time.perf_counter()
        n = state.get("replans", 0) + 1
        pools = dict(state["pools"])
        queries = state.get("followups") or ([state["missing"]] if state.get("missing") else [])
        for i, query in enumerate(queries):
            pools[f"replan{n}:{i}"] = passages(query, search.pool(top_k))
        return {
            "pools": pools,
            "replans": n,
            **step(state, "replan", t0, attempt=n, queries=queries),
        }

    def route(state: AgentState) -> str:
        if state["enough"]:
            return "done"
        if state.get("replans", 0) < MAX_REPLANS and state["hits"]:
            return "replan"
        return "done"

    g = StateGraph(AgentState)
    g.add_node("classify", classify)
    g.add_node("retrieve", retrieve)
    g.add_node("check_evidence", check_evidence)
    g.add_node("replan", replan)
    g.add_edge(START, "classify")
    g.add_edge("classify", "retrieve")
    g.add_edge("retrieve", "check_evidence")
    g.add_conditional_edges("check_evidence", route, {"replan": "replan", "done": END})
    g.add_edge("replan", "check_evidence")
    return g.compile()


def run_agent(
    question: str,
    *,
    store: GraphStore,
    emb: Embedder,
    llm: BaseChatModel,
    llm_id: str,
    agent_llm: BaseChatModel,
    top_k: int,
    search: Search | None = None,
) -> AnswerResult:
    """Plan and check retrieval with the agent, then answer or refuse."""
    t0 = time.perf_counter()
    search = search or Search()
    agent = build_agent(store=store, emb=emb, agent_llm=agent_llm, top_k=top_k, search=search)
    state: AgentState = agent.invoke({"question": question})
    hits = state.get("hits", [])
    facts = render_facts(state.get("facts", []), hits)
    t1 = time.perf_counter()

    retrieval = {
        "strategy": "agent_pipeline",
        "top_k": top_k,
        "type": state.get("qtype"),
        "plan": state.get("plan"),
        "reason": state.get("reason"),
        "linked_entities": state.get("linked", []),
        "paths": state.get("paths", []),
        "facts": facts,
        "cypher": state.get("cypher", []),
        "steps": state.get("steps", []),
        "search": search.describe(),
        "hits": [h.id for h in hits],
    }
    agent_tokens = state.get("tokens", 0)
    if not state.get("enough"):
        # The evidence check never passed: refuse without calling the answer model.
        trace = {
            "retrieval": retrieval,
            "agent": {"tokens": agent_tokens, "refused_by": "check_evidence"},
            "seconds": {"retrieval": round(t1 - t0, 2), "answer": 0.0},
        }
        generated = {"text": "", "refused": True, "usage": {}}
        return finalize(question, "agent_pipeline", hits, generated, trace, state.get("paths", []))

    generated = generate_answer(question, hits, llm, facts)
    t2 = time.perf_counter()
    trace = {
        "retrieval": retrieval,
        "agent": {"tokens": agent_tokens},
        "llm": {"model": llm_id, "usage": generated["usage"]},
        "seconds": {"retrieval": round(t1 - t0, 2), "answer": round(t2 - t1, 2)},
    }
    return finalize(question, "agent_pipeline", hits, generated, trace, state.get("paths", []))
