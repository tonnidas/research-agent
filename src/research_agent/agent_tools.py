"""agent_tools: a tool-calling chat agent over the MCP server.

    START --> agent (LLM with MCP tools) --tool calls--> tools --> agent --> ... --> END

The LLM decides whether to search, what to search for, and when it has enough. It sees
the whole conversation (a checkpointer keeps one thread per chat session), so follow-ups
need no rewrite step. finalize() then checks the answer's citations against the passages
the tools returned in this session.

The agent reaches the corpus only through MCP: over stdio (a subprocess, as any MCP
client would) or in memory (the same server in-process, for eval and tests).
"""

from __future__ import annotations

import asyncio
import gc
import json
import operator
import re
import sys
import time
import uuid
from contextlib import asynccontextmanager
from typing import Annotated

from fastmcp import Client
from fastmcp.client.transports import StdioTransport
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.messages.utils import count_tokens_approximately, trim_messages
from langchain_core.tools import StructuredTool
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph

from .answer import NOT_SUPPORTED, AnswerResult, Citation
from .config import Config
from .db import ChunkHit
from .workspace import REPO_ROOT

# Tool calls the agent may make in one turn; after that it must answer.
MAX_TOOL_CALLS = 6
# History the LLM sees, by approximate token count. Tool results are long passages.
HISTORY_TOKENS = 24_000
# A chunk ID is "<paper id>:<section>:<index>", e.g. 2007.02133:4:0.
CHUNK_ID = r"[A-Za-z0-9._/-]+:\d+:\d+"
CITATION_RE = re.compile(rf"\[\s*({CHUNK_ID}(?:\s*[,;]\s*{CHUNK_ID})*)\s*\]")

SYSTEM_PROMPT = f"""You are a research assistant for a corpus of graph machine learning \
papers. You answer only from the corpus, using the tools to search and read it.

How to work:
- For any question about the papers, search before answering. Start with \
search_passages; use search_graph when the question names methods, datasets, or problems; \
use find_entity, get_neighborhood, and run_cypher for structured questions such as \
counts or "which papers use both X and Y" (call graph_schema first, and return paths or \
relationships so you get source_chunk_ids to cite); use get_passage to read a passage in \
full. Search again with other words if the results do not answer the question.
- Messages that are not about the papers (greetings, thanks, what you can do) need no \
search and no citations.

How to answer:
- End every sentence that states a fact from the papers with the chunk IDs of the \
passages that support it, in square brackets, for example [2007.02133:4:0] or \
[2006.04131:2:2, 2010.14945:3:1]. Cite only chunk IDs that tools returned.
- Use no outside knowledge about the papers. Do not guess.
- If the corpus does not contain the answer after searching, reply starting with \
{NOT_SUPPORTED}, then one sentence on what you looked for.
- Be concise: a few sentences, or a short list when asked for several items."""

FORCE_ANSWER = (
    f"You have used the maximum of {MAX_TOOL_CALLS} tool calls for this question. Answer now "
    f"from the passages you have, with citations, or reply starting with {NOT_SUPPORTED}."
)


class AgentState(MessagesState):
    # Tool calls in the current turn; the caller resets it to 0 for each new message.
    tool_calls: int
    # Every passage a tool returned in this session, by chunk ID.
    passages: Annotated[dict, operator.or_]
    # Chunk IDs in the order tools first returned them (the retrieval ranking for eval).
    seen: Annotated[list, operator.add]
    # One record per tool call, for the trace.
    calls: Annotated[list, operator.add]


def _collect_passages(value, found: dict) -> None:
    """Every dict with a chunk_id and text, anywhere in a tool result."""
    if isinstance(value, dict):
        if "chunk_id" in value and "text" in value:
            found.setdefault(value["chunk_id"], value)
        for v in value.values():
            _collect_passages(v, found)
    elif isinstance(value, list):
        for v in value:
            _collect_passages(v, found)


class ToolAgent:
    """One compiled agent graph over an open MCP client; one thread per chat session."""

    def __init__(self, llm: BaseChatModel, llm_id: str, client: Client):
        self.llm = llm
        self.llm_id = llm_id
        self.client = client
        self.graph = None

    async def start(self) -> None:
        mcp_tools = await self.client.list_tools()

        async def unused(**_):  # tools run in the tools node, not through LangChain
            raise RuntimeError("tools are called by the tools node")

        schemas = [
            StructuredTool(
                name=t.name,
                description=t.description or t.name,
                args_schema=t.input_schema,
                coroutine=unused,
            )
            for t in mcp_tools
        ]
        bound = self.llm.bind_tools(schemas)
        if type(self.llm).__name__ == "ChatBedrockConverse":
            # Bedrock prompt caching: langchain-aws puts cache points after the tools, the
            # system prompt and the latest messages, so each call in a turn reads the
            # previous call's prompt from cache. Claude Haiku 4.5 caches only prefixes of
            # 4,096 tokens or more.
            bound = bound.bind(cache_control={"type": "ephemeral"})

        def history(state: AgentState) -> list:
            """The current turn in full, plus earlier turns as question-and-answer pairs.

            Earlier tool calls and results are dropped: they are long, and the answers
            that used them stay. Only the earlier turns are trimmed to fit the budget.
            """
            msgs = state["messages"]
            last_human = max(i for i, m in enumerate(msgs) if m.type == "human")
            current = msgs[last_human:]
            older = [
                m
                for m in msgs[:last_human]
                if m.type == "human" or (m.type == "ai" and not m.tool_calls)
            ]
            budget = HISTORY_TOKENS - count_tokens_approximately(current)
            if budget <= 0 or not older:
                return current
            kept = trim_messages(
                older,
                max_tokens=budget,
                token_counter=count_tokens_approximately,
                strategy="last",
                start_on="human",
            )
            return [*kept, *current]

        async def agent(state: AgentState) -> dict:
            messages = [SystemMessage(SYSTEM_PROMPT), *history(state)]
            if state.get("tool_calls", 0) < MAX_TOOL_CALLS:
                return {"messages": [await bound.ainvoke(messages)]}
            # Same model, tools and prefix as the earlier calls, so the prompt is read from
            # cache; the instruction goes last. Tool calls it still makes are dropped.
            reply = await bound.ainvoke([*messages, HumanMessage(FORCE_ANSWER)])
            if reply.tool_calls:
                text = reply.content if isinstance(reply.content, str) else _text(reply.content)
                reply = AIMessage(content=text, usage_metadata=reply.usage_metadata)
            return {"messages": [reply]}

        async def tools(state: AgentState) -> dict:
            last = state["messages"][-1]
            out, found, calls = [], {}, []
            for call in last.tool_calls:
                t0 = time.perf_counter()
                record = {"name": call["name"], "args": call["args"]}
                try:
                    result = await self.client.call_tool(call["name"], call["args"])
                    data = result.structured_content
                    if data is None:
                        data = {"text": "\n".join(getattr(c, "text", "") for c in result.content)}
                    before = len(found)
                    _collect_passages(data, found)
                    record["passages"] = len(found) - before
                    content = json.dumps(data, ensure_ascii=False)
                except Exception as e:  # the model sees the error and can try again
                    record["error"] = f"{type(e).__name__}: {e}"
                    content = f"Error: {e}"
                record["seconds"] = round(time.perf_counter() - t0, 2)
                calls.append(record)
                out.append(ToolMessage(content=content, tool_call_id=call["id"]))
            new_ids = [cid for cid in found if cid not in state.get("passages", {})]
            return {
                "messages": out,
                "tool_calls": state.get("tool_calls", 0) + len(last.tool_calls),
                "passages": found,
                "seen": new_ids,
                "calls": calls,
            }

        def route(state: AgentState) -> str:
            last = state["messages"][-1]
            return "tools" if isinstance(last, AIMessage) and last.tool_calls else END

        g = StateGraph(AgentState)
        g.add_node("agent", agent)
        g.add_node("tools", tools)
        g.add_edge(START, "agent")
        g.add_conditional_edges("agent", route, {"tools": "tools", END: END})
        g.add_edge("tools", "agent")
        self.graph = g.compile(checkpointer=MemorySaver())

    async def ask(self, message: str, thread_id: str) -> AnswerResult:
        """One user turn in a session. The thread keeps earlier turns and passages."""
        config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 4 * MAX_TOOL_CALLS}
        before = await self.graph.aget_state(config)
        prior_messages = len(before.values.get("messages", [])) if before.values else 0
        prior_calls = len(before.values.get("calls", [])) if before.values else 0
        prior_seen = len(before.values.get("seen", [])) if before.values else 0
        t0 = time.perf_counter()
        state = await self.graph.ainvoke(
            {"messages": [("human", message)], "tool_calls": 0}, config=config
        )
        seconds = round(time.perf_counter() - t0, 2)
        turn = state["messages"][prior_messages:]
        usage = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
        cache = {"cache_read": 0, "cache_write": 0}
        for m in turn:
            meta = getattr(m, "usage_metadata", None) or {}
            for k in usage:
                usage[k] += meta.get(k, 0)
            details = meta.get("input_token_details") or {}
            cache["cache_read"] += details.get("cache_read", 0)
            # langchain-aws reports writes per TTL and sets cache_creation to 0.
            writes = ("cache_creation", "ephemeral_5m_input_tokens", "ephemeral_1h_input_tokens")
            cache["cache_write"] += sum(details.get(k, 0) for k in writes)
        usage |= cache  # input_tokens includes the cached tokens
        trace = {
            "retrieval": {
                "strategy": "agent_tools",
                "tool_calls": state.get("calls", [])[prior_calls:],
                "hits": state.get("seen", [])[prior_seen:],
            },
            "llm": {"model": self.llm_id, "usage": usage},
            "seconds": {"total": seconds},
        }
        reply = turn[-1]
        text = reply.content if isinstance(reply.content, str) else _text(reply.content)
        return await finalize(
            self.client,
            message,
            text,
            state.get("passages", {}),
            state.get("seen", [])[prior_seen:],
            trace,
        )


def _text(content) -> str:
    """Text parts of a structured message content (Bedrock returns a list of blocks)."""
    parts = []
    for block in content:
        if isinstance(block, dict) and block.get("type") == "text":
            parts.append(block["text"])
        elif isinstance(block, str):
            parts.append(block)
    return "".join(parts)


def _hit(p: dict) -> ChunkHit:
    return ChunkHit(
        p["chunk_id"],
        p.get("text", ""),
        p.get("paper_id", p["chunk_id"].split(":")[0]),
        p.get("paper_title", ""),
        p.get("section", ""),
        p.get("section_kind", ""),
        p.get("page_start") or 0,
        p.get("page_end") or 0,
        float(p.get("score") or 0.0),
    )


async def finalize(
    client: Client, question: str, text: str, passages: dict, turn_ids: list[str], trace: dict
) -> AnswerResult:
    """Number the [chunk_id] citations, drop ones no tool returned, and flag refusals."""
    words = text.split()
    retrieved = [_hit(passages[cid]) for cid in turn_ids if cid in passages]
    if words and words[0].strip(".:,").upper() == NOT_SUPPORTED:
        return AnswerResult(question, "agent_tools", "", True, [], retrieved, trace=trace)

    numbers: dict[str, int] = {}
    invalid: list[str] = []
    known = dict(passages)

    async def resolve(cid: str) -> bool:
        if cid in known:
            return True
        try:  # cited from a graph fact or edge: read it to confirm it exists
            data = (await client.call_tool("get_passage", {"chunk_id": cid})).structured_content
        except Exception:
            return False
        known[cid] = data
        return True

    ids_in_text = [i for m in CITATION_RE.finditer(text) for i in re.split(r"\s*[,;]\s*", m[1])]
    valid = {cid for cid in dict.fromkeys(ids_in_text) if await resolve(cid)}

    def renumber(match: re.Match) -> str:
        out = []
        for cid in re.split(r"\s*[,;]\s*", match[1]):
            if cid in valid:
                numbers.setdefault(cid, len(numbers) + 1)
                out.append(f"[{numbers[cid]}]")
            else:
                invalid.append(cid)
        return "".join(out)

    answer = CITATION_RE.sub(renumber, text).strip()
    citations = [
        Citation(
            number=n,
            chunk_id=cid,
            paper_id=known[cid].get("paper_id", cid.split(":")[0]),
            paper_title=known[cid].get("paper_title", ""),
            section_title=known[cid].get("section", ""),
            pages=known[cid].get("pages", ""),
            text=known[cid].get("text", ""),
        )
        for cid, n in numbers.items()
    ]
    warnings = []
    if invalid:
        warnings.append(f"removed citations to passages no tool returned: {sorted(set(invalid))}")
    if not citations and trace["retrieval"]["tool_calls"]:
        warnings.append("the answer cites no passages")
    return AnswerResult(
        question, "agent_tools", answer, False, citations, retrieved, warnings, trace
    )


@asynccontextmanager
async def open_agent(
    config: Config, llm: BaseChatModel, llm_id: str, *, transport: str = "stdio", corpus=None
):
    """An agent connected to the MCP server: "stdio" starts `research_agent.py mcp` as a
    subprocess; "memory" runs the same server in this process (corpus lets tests pass
    fakes)."""
    if transport == "stdio":
        target = StdioTransport(
            command=sys.executable, args=[str(REPO_ROOT / "research_agent.py"), "mcp"]
        )
    elif transport == "memory":
        from .mcp_server import build_server

        target = build_server(config, corpus)
    else:
        raise ValueError(f"unknown transport {transport!r}")
    async with Client(target) as client:
        agent = ToolAgent(llm, llm_id, client)
        await agent.start()
        yield agent


class SyncAgent:
    """The async agent behind a plain function call, for the CLI and eval.

    Keeps one event loop and one MCP connection open for its lifetime."""

    def __init__(self, config: Config, llm: BaseChatModel, llm_id: str, **kwargs):
        self._loop = asyncio.new_event_loop()
        self._cm = open_agent(config, llm, llm_id, **kwargs)
        self.agent: ToolAgent = self._loop.run_until_complete(self._cm.__aenter__())

    def ask(self, message: str, thread_id: str | None = None) -> AnswerResult:
        return self._loop.run_until_complete(self.agent.ask(message, thread_id or new_thread()))

    def close(self) -> None:
        try:
            self._loop.run_until_complete(self._cm.__aexit__(None, None, None))
        finally:
            # Let the MCP transport clean up while the loop is still open; otherwise its
            # finalizer runs later and fails on the closed loop.
            self._cm = self.agent = None
            gc.collect()
            self._loop.close()

    def __enter__(self) -> SyncAgent:
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def new_thread() -> str:
    return uuid.uuid4().hex
