"""MCP server: search and read the paper corpus. The logic lives in retrieval/corpus.py.

MCP clients start it over stdio (`research_agent.py mcp`); the chat agent runs it in
process. Neither opens a network port. Every tool is read-only; the only model call is
the reranker. Answering is the agent's job, not the server's.
"""

from __future__ import annotations

from fastmcp import FastMCP

from ..retrieval import corpus

INSTRUCTIONS = """Search and read a corpus of research papers on graph machine learning,
stored as a knowledge graph (methods, datasets, problems, concepts, papers, authors) plus
text passages. Every passage has a chunk_id; cite passages by chunk_id. Start with
search_passages for most questions; use search_graph when the question names methods,
datasets, or problems; use find_entity, get_neighborhood, and run_cypher (after
graph_schema) for structured questions such as counts or "which papers use both X and Y"."""

READ_ONLY = {"readOnlyHint": True, "openWorldHint": False}


def build_server(c: corpus.Corpus) -> FastMCP:
    mcp = FastMCP("research_agent", instructions=INSTRUCTIONS)

    @mcp.tool(annotations=READ_ONLY)
    def search_passages(query: str, k: int = 8) -> dict:
        """Find passages by meaning and keywords (vector + BM25), reranked. Returns up to k
        (max 20) passages with chunk_id, paper, section, pages, and text."""
        return corpus.search_passages(c, query, k)

    @mcp.tool(annotations=READ_ONLY)
    def search_graph(question: str, k: int = 8) -> dict:
        """Follow knowledge-graph paths from the methods, datasets, and problems named in the
        question. Returns linked entities, paths, facts (each with the chunk_ids that state
        it), and the supporting passages. Empty, with a note, if the question names nothing
        in the graph."""
        return corpus.search_graph(c, question, k)

    @mcp.tool(annotations=READ_ONLY)
    def graph_schema() -> dict:
        """Node labels, relationship patterns, and properties of the graph. Read this before
        writing Cypher for run_cypher."""
        return corpus.graph_schema(c)

    @mcp.tool(annotations=READ_ONLY)
    def run_cypher(cypher: str) -> dict:
        """Run one read-only Cypher query (MATCH ... RETURN ...) and get the rows. Write,
        admin, and procedure clauses are rejected; at most 50 rows; 5 s timeout. Returned
        paths and relationships include source_chunk_ids."""
        return corpus.run_cypher(c, cypher)

    @mcp.tool(annotations=READ_ONLY)
    def get_passage(chunk_id: str, context: int = 0) -> dict:
        """The full text of a passage with its paper, section, and pages. context=1 also
        returns the passages just before and after it."""
        return corpus.get_passage(c, chunk_id, context)

    @mcp.tool(annotations=READ_ONLY)
    def list_papers() -> dict:
        """Every paper in the corpus: arXiv ID, title, year, venue, and authors."""
        return corpus.list_papers(c)

    @mcp.tool(annotations=READ_ONLY)
    def get_paper(paper_id: str) -> dict:
        """One paper: metadata, authors, section titles, and which papers in the corpus it
        cites or is cited by."""
        return corpus.get_paper(c, paper_id)

    @mcp.tool(annotations=READ_ONLY)
    def find_entity(name: str) -> dict:
        """Look up a method, dataset, problem, concept, paper, or researcher by name or
        alias. Returns the exact match and close matches with label and id."""
        return corpus.find_entity(c, name)

    @mcp.tool(annotations=READ_ONLY)
    def get_neighborhood(entity_id: str, label: str, hops: int = 1) -> dict:
        """An entity's graph neighborhood (hops 1 to 3): nodes, and edges with the chunk_ids
        and an evidence snippet that state them. Take entity_id and label from find_entity.

        Warning: results can be very large. hops=1 is about 3k to 13k tokens; hops=2 is
        about 30k to 50k tokens (400 to 480 edges), because shared datasets and baselines
        connect to most papers; hops=3 is larger still. Use hops=1 unless you need paths
        through neighbors, and prefer search_passages for questions about what papers say."""
        return corpus.get_neighborhood(c, entity_id, label, hops)

    return mcp
