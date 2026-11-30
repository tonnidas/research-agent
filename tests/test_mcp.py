import asyncio

import pytest
from fastmcp import Client
from fastmcp.exceptions import ToolError
from test_corpus import Emb, Store

from research_agent.chat.mcp_server import build_server
from research_agent.retrieval.corpus import Corpus
from research_agent.retrieval.search import Search

TOOLS = {
    "search_passages",
    "search_graph",
    "graph_schema",
    "run_cypher",
    "get_passage",
    "list_papers",
    "get_paper",
    "find_entity",
    "get_neighborhood",
}


@pytest.fixture
def server():
    return build_server(Corpus(Store(), Emb(), Search()))


def call(server, tool, **args):
    async def go():
        async with Client(server) as c:
            return await c.call_tool(tool, args)

    return asyncio.run(go()).structured_content


def test_lists_the_read_only_tools(server):
    async def go():
        async with Client(server) as c:
            return await c.list_tools()

    listed = {t.name: t for t in asyncio.run(go())}
    assert set(listed) == TOOLS
    assert all(t.annotations.read_only_hint for t in listed.values())
    assert all(t.description for t in listed.values())


def test_tools_return_structured_results(server):
    out = call(server, "search_passages", query="false negatives", k=2)
    assert out["passages"][0]["chunk_id"] == "p1:1:0"
    assert call(server, "get_passage", chunk_id="p1:1:0")["pages"] == "pp. 2-3"
    assert call(server, "list_papers")["papers"][0]["id"] == "p1"
    assert (
        call(server, "run_cypher", cypher="MATCH (d:Dataset) RETURN d.name AS name")["count"] == 1
    )


def test_errors_become_tool_errors(server):
    with pytest.raises(ToolError, match="read queries"):
        call(server, "run_cypher", cypher="MATCH (n) DETACH DELETE n")
    with pytest.raises(ToolError, match="no passage"):
        call(server, "get_passage", chunk_id="missing:0:0")
