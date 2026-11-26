"""MCP server: the project's question answering and graph lookups as MCP tools.

Runs over stdio only (`research_agent.py mcp`): the MCP client starts it as a
subprocess, so it opens no network port. Tools are read-only apart from the model
calls `ask` makes; uploads and sync stay in the CLI and the web UI.
"""

from __future__ import annotations

from dataclasses import asdict
from typing import Literal

from fastmcp import FastMCP

from .answer import ask as answer_question
from .api.app import Services
from .chat import rewrite_question
from .explore import find_entity, neighborhood
from .models import model_id
from .pipeline.run import paper_statuses

INSTRUCTIONS = """Answers questions about a corpus of research papers (graph ML) using a
knowledge graph plus passage search. Every answer cites passages by number; the
citations list gives each passage's paper, pages, and chunk ID. An answer with
refused=true means the corpus does not support an answer. Use search_entities and
neighborhood to explore methods, datasets, and problems, and get_chunk to read a
cited passage in full."""


def build_server(services: Services) -> FastMCP:
    mcp = FastMCP("research_agent", instructions=INSTRUCTIONS)
    s = services

    @mcp.tool(annotations={"readOnlyHint": True, "openWorldHint": False})
    def ask(
        question: str,
        strategy: Literal["auto", "hybrid", "vector", "graph"] = "auto",
        history: list[dict] | None = None,
        include_trace: bool = False,
    ) -> dict:
        """Answer a question from the papers, with numbered citations.

        history: earlier turns as [{"question": ..., "answer": ...}], used to resolve
        follow-ups such as "which datasets do they use?".
        """
        emb, answer_llm, agent_llm, search = s.models()
        pairs = [(h.get("question", ""), h.get("answer", "")) for h in history or []]
        standalone = rewrite_question(agent_llm, pairs, question)
        result = answer_question(
            standalone,
            store=s.get_store(),
            emb=emb,
            llm=answer_llm,
            llm_id=model_id(s.config.models.answer),
            top_k=s.config.retrieval.top_k,
            strategy=strategy,
            agent_llm=agent_llm,
            search=search,
        )
        out = {
            "question": question,
            "standalone": standalone,
            "strategy": strategy,
            "answer": result.answer,
            "refused": result.refused,
            "citations": [asdict(c) for c in result.citations],
            "graph_paths": result.graph_paths,
            "warnings": result.warnings,
        }
        if include_trace:
            out["trace"] = result.trace
        return out

    @mcp.tool(annotations={"readOnlyHint": True, "openWorldHint": False})
    def search_entities(name: str) -> dict:
        """Find an entity (method, dataset, problem, concept, paper, researcher) by name or
        alias. Returns the exact match, if any, and close matches."""
        match, others = find_entity(s.get_store().entity_catalog(), name)
        return {"match": match, "others": others}

    @mcp.tool(annotations={"readOnlyHint": True, "openWorldHint": False})
    def get_neighborhood(entity_id: str, label: str, hops: int = 1) -> dict:
        """An entity's graph neighborhood: nodes, and edges with their evidence chunk IDs.
        Take entity_id and label from search_entities. hops is 1 to 3."""
        hops = max(1, min(3, hops))
        store = s.get_store()
        entity = next(
            (r for r in store.entity_catalog() if r["label"] == label and r["id"] == entity_id),
            None,
        )
        if entity is None:
            raise ValueError(f"no {label} with id {entity_id}; use search_entities first")
        nb = neighborhood(store, entity, hops)
        return {
            "center": nb.center,
            "nodes": list(nb.nodes.values()),
            "edges": [asdict(e) for e in nb.edges],
        }

    @mcp.tool(annotations={"readOnlyHint": True, "openWorldHint": False})
    def get_chunk(chunk_id: str) -> dict:
        """The full text of a passage, with its paper and pages, e.g. a cited chunk ID."""
        hits = s.get_store().chunks_by_ids([chunk_id])
        if not hits:
            raise ValueError(f"no chunk {chunk_id}")
        return asdict(hits[0])

    @mcp.tool(annotations={"readOnlyHint": True, "openWorldHint": False})
    def corpus_status() -> dict:
        """The papers in the corpus with their build state, plus graph counts."""
        papers = [
            {"paper_id": p.paper_id, "title": p.title, "state": p.state}
            for p in paper_statuses(s.ws, s.config)
        ]
        return {"papers": papers, "graph": s.get_store().graph_counts()}

    return mcp
