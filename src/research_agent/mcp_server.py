"""MCP server: search and read the paper corpus. The logic lives in tools.py.

Runs over stdio only (`research_agent.py mcp`): the MCP client starts it as a
subprocess, so it opens no network port. Every tool is read-only; the only model
call is the reranker. Answering is the agent's job, not the server's.
"""

from __future__ import annotations

from fastmcp import FastMCP

from . import tools
from .config import Config
from .db import GraphStore
from .models import embedder
from .retrieval.search import Search

INSTRUCTIONS = """Search and read a corpus of research papers on graph machine learning,
stored as a knowledge graph (methods, datasets, problems, concepts, papers, authors) plus
text passages. Every passage has a chunk_id; cite passages by chunk_id. Start with
search_passages for most questions; use search_graph when the question names methods,
datasets, or problems; use find_entity, get_neighborhood, and run_cypher (after
graph_schema) for structured questions such as counts or "which papers use both X and Y"."""

READ_ONLY = {"readOnlyHint": True, "openWorldHint": False}


class LazyCorpus:
    """Connects to Neo4j and builds the embedder on the first tool call."""

    def __init__(self, config: Config, corpus: tools.Corpus | None = None):
        self.config = config
        self._corpus = corpus

    def get(self) -> tools.Corpus:
        if self._corpus is None:
            self._corpus = tools.Corpus(
                GraphStore.connect(self.config),
                embedder(self.config),
                Search.from_config(self.config),
            )
        return self._corpus


def build_server(config: Config, corpus: tools.Corpus | None = None) -> FastMCP:
    mcp = FastMCP("research_agent", instructions=INSTRUCTIONS)
    c = LazyCorpus(config, corpus)

    @mcp.tool(annotations=READ_ONLY)
    def search_passages(query: str, k: int = 8) -> dict:
        """Find passages by meaning and keywords (vector + BM25), reranked. Returns up to k
        (max 20) passages with chunk_id, paper, section, pages, and text."""
        return tools.search_passages(c.get(), query, k)

    @mcp.tool(annotations=READ_ONLY)
    def search_graph(question: str, k: int = 8) -> dict:
        """Follow knowledge-graph paths from the methods, datasets, and problems named in the
        question. Returns linked entities, paths, facts (each with the chunk_ids that state
        it), and the supporting passages. Empty, with a note, if the question names nothing
        in the graph."""
        return tools.search_graph(c.get(), question, k)

    @mcp.tool(annotations=READ_ONLY)
    def graph_schema() -> dict:
        """Node labels, relationship patterns, and properties of the graph. Read this before
        writing Cypher for run_cypher."""
        return tools.graph_schema(c.get())

    @mcp.tool(annotations=READ_ONLY)
    def run_cypher(cypher: str) -> dict:
        """Run one read-only Cypher query (MATCH ... RETURN ...) and get the rows. Write,
        admin, and procedure clauses are rejected; at most 50 rows; 5 s timeout. Returned
        paths and relationships include source_chunk_ids."""
        return tools.run_cypher(c.get(), cypher)

    @mcp.tool(annotations=READ_ONLY)
    def get_passage(chunk_id: str, context: int = 0) -> dict:
        """The full text of a passage with its paper, section, and pages. context=1 also
        returns the passages just before and after it."""
        return tools.get_passage(c.get(), chunk_id, context)

    @mcp.tool(annotations=READ_ONLY)
    def list_papers() -> dict:
        """Every paper in the corpus: arXiv ID, title, year, venue, and authors."""
        return tools.list_papers(c.get())

    @mcp.tool(annotations=READ_ONLY)
    def get_paper(paper_id: str) -> dict:
        """One paper: metadata, authors, section titles, and which papers in the corpus it
        cites or is cited by."""
        return tools.get_paper(c.get(), paper_id)

    @mcp.tool(annotations=READ_ONLY)
    def find_entity(name: str) -> dict:
        """Look up a method, dataset, problem, concept, paper, or researcher by name or
        alias. Returns the exact match and close matches with label and id."""
        return tools.find_entity(c.get(), name)

    @mcp.tool(annotations=READ_ONLY)
    def get_neighborhood(entity_id: str, label: str, hops: int = 1) -> dict:
        """An entity's graph neighborhood (hops 1 to 3): nodes, and edges with the chunk_ids
        and an evidence snippet that state them. Take entity_id and label from find_entity.

        Warning: results can be very large. hops=1 is about 3k to 13k tokens; hops=2 is
        about 30k to 50k tokens (400 to 480 edges), because shared datasets and baselines
        connect to most papers; hops=3 is larger still. Use hops=1 unless you need paths
        through neighbors, and prefer search_passages for questions about what papers say."""
        return tools.get_neighborhood(c.get(), entity_id, label, hops)

    return mcp
