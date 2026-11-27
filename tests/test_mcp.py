import asyncio

import pytest
from fastmcp import Client
from test_api import Store, services

from research_agent.mcp_server import build_server
from research_agent.workspace import Workspace


@pytest.fixture
def server(tmp_path):
    ws = Workspace(tmp_path)
    ws.data_dir.mkdir(parents=True, exist_ok=True)
    ws.ensure_subdirs()
    return build_server(services(ws, store=Store()))


def call(server, tool, **args):
    async def go():
        async with Client(server) as c:
            return await c.call_tool(tool, args)

    return asyncio.run(go()).structured_content


def test_lists_read_only_tools(server):
    async def go():
        async with Client(server) as c:
            return await c.list_tools()

    tools = {t.name: t for t in asyncio.run(go())}
    assert set(tools) == {
        "ask",
        "search_entities",
        "get_neighborhood",
        "get_chunk",
        "corpus_status",
    }
    assert all(t.annotations.read_only_hint for t in tools.values())


def test_ask_rewrites_follow_ups_and_cites(server):
    out = call(
        server,
        "ask",
        question="Which datasets does it use?",
        strategy="vector",
        history=[{"question": "What is GRACE?", "answer": "A contrastive method [1]."}],
    )
    assert out["standalone"] == "Which datasets does GRACE use?"
    assert out["answer"] == "GRACE uses Cora [1]."
    assert out["citations"][0]["chunk_id"] == "p1:1:0"
    assert "trace" not in out
    with_trace = call(server, "ask", question="q", strategy="vector", include_trace=True)
    assert with_trace["trace"]["retrieval"]["strategy"] == "vector"


def test_entity_lookup_neighborhood_and_chunk(server):
    found = call(server, "search_entities", name="grace")
    assert found["match"]["id"] == "grace"
    nb = call(server, "get_neighborhood", entity_id="grace", label="Method")
    assert [(e["start"], e["end"]) for e in nb["edges"]] == [("grace", "cora")]
    chunk = call(server, "get_chunk", chunk_id="p1:1:0")
    assert chunk["page_start"] == 2
    assert call(server, "corpus_status")["graph"] == {"papers": 1, "chunks": 1}


def test_unknown_ids_raise_tool_errors(server):
    from fastmcp.exceptions import ToolError

    with pytest.raises(ToolError, match="search_entities first"):
        call(server, "get_neighborhood", entity_id="nope", label="Method")
    with pytest.raises(ToolError, match="no chunk"):
        call(server, "get_chunk", chunk_id="missing")
