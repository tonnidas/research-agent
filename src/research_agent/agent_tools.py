"""agent_tools: the chat agent. A tool-calling LLM with search_papers plus the MCP tools.

    START --> agent --search_papers--> tools --> reply --> END
                |  ^
                |  +--other MCP tools-- tools
                +--no tool call--> END

search_papers (local, preferred) runs the agent_pipeline strategy on a standalone
question the LLM writes from the conversation: agent_pipeline retrieval, then the answer
step over the top passages (answer.ask). Its result is the turn's answer; the chat LLM
never sees the passages. The other tools come from the MCP server (over stdio, or in
memory for tests) for quick lookups; for those, the chat LLM writes the answer itself and
finalize() checks its [chunk_id] citations.

The agent keeps no state between turns: each turn gets the earlier turns as
(message, reply) pairs, from the shared chat history (chat.ChatHistory).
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
from collections.abc import Callable, Sequence
from contextlib import asynccontextmanager
from typing import Annotated

from fastmcp import Client
from fastmcp.client.transports import StdioTransport
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.messages.utils import count_tokens_approximately, trim_messages
from langchain_core.tools import StructuredTool
from langgraph.graph import END, START, MessagesState, StateGraph
from pydantic import BaseModel, Field

from .answer import NOT_SUPPORTED, REFUSED_REPLY, AnswerResult, Citation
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

SEARCH_PAPERS = "search_papers"

SYSTEM_PROMPT = f"""You are a research assistant for a corpus of graph machine learning \
papers. You answer only from the corpus.

How to work:
- For any question about what the papers say, propose, find, or compare, call \
search_papers first, before any other tool, and only once. Give it a standalone \
question: replace "they", "it", "the same ones", and other references with what they \
refer to in the conversation, and keep the whole intent, including comparisons with \
earlier answers. For example, after an answer listing DGI's datasets (Cora, Citeseer), \
"Does MVGRL beat it on those?" becomes "Does MVGRL outperform DGI on Cora and \
Citeseer?". search_papers searches the \
passages and the knowledge graph, checks the evidence, and writes the cited answer for \
you; the turn ends there.
- Use the other tools only for quick lookups: the paper list or one paper's metadata \
(list_papers, get_paper), counts and structured graph queries (graph_schema, then \
run_cypher), an entity's neighbors (find_entity, then get_neighborhood with hops=1), or \
a passage the user names (get_passage).
- Messages that are not about the papers (greetings, thanks, what you can do) need no \
tools and no citations.

When you answer from the quick-lookup tools:
- Start directly with the answer. Do not describe your searches.
- End every sentence that states a fact from the papers with the chunk IDs of the \
passages that support it, in square brackets, for example [2007.02133:4:0]. Cite only \
chunk IDs that tools returned.
- Use no outside knowledge and nothing from earlier answers that the tools did not \
return. Do not guess. If a passage gives a count but names fewer items, say which are \
missing.
- If the tools do not contain the answer, reply starting with {NOT_SUPPORTED}, then one \
sentence on what you looked for.
- Be concise: a few sentences, or a short list when asked for several items."""


class SearchPapersArgs(BaseModel):
    question: str = Field(
        description="The user's question rewritten to stand alone, with every reference "
        "to the conversation replaced by the names it refers to."
    )


FORCE_ANSWER = (
    f"You have used the maximum of {MAX_TOOL_CALLS} tool calls for this question. Answer now "
    f"from the passages you have, with citations, or reply starting with {NOT_SUPPORTED}."
)


class AgentState(MessagesState):
    # Tool calls in the current turn; the caller resets it to 0 for each new message.
    tool_calls: int
    # Every passage a tool returned in this turn, by chunk ID.
    passages: Annotated[dict, operator.or_]
    # Chunk IDs in the order tools first returned them (the retrieval ranking for eval).
    seen: Annotated[list, operator.add]
    # One record per tool call, for the trace.
    calls: Annotated[list, operator.add]
    # True once search_papers answered this turn; the caller resets it for each message.
    answered: bool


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
    """One compiled agent graph over an open MCP client. It keeps nothing between turns.

    research answers one standalone question (agent_pipeline retrieval plus the answer
    step); without it, search_papers returns an error to the model."""

    def __init__(
        self,
        llm: BaseChatModel,
        llm_id: str,
        client: Client,
        research: Callable[[str], AnswerResult] | None = None,
    ):
        self.llm = llm
        self.llm_id = llm_id
        self.client = client
        self.research = research
        self.graph = None
        # search_papers results for the turns in progress, by run ID.
        self._answers: dict[str, AnswerResult] = {}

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
        schemas.insert(
            0,
            StructuredTool(
                name=SEARCH_PAPERS,
                description="Answer a question about the papers with citations: searches "
                "passages and the knowledge graph, checks the evidence, searches again if "
                "needed, and writes the answer. Preferred for any question about the content "
                "of the papers. Call it once per question.",
                args_schema=SearchPapersArgs,
                coroutine=unused,
            ),
        )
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

        async def tools(state: AgentState, config) -> dict:
            last = state["messages"][-1]
            thread_id = config["configurable"]["thread_id"]
            out, found, calls = [], {}, []
            answered = False
            for call in last.tool_calls:
                t0 = time.perf_counter()
                record = {"name": call["name"], "args": call["args"]}
                if call["name"] == SEARCH_PAPERS:
                    if answered or self.research is None:
                        record["error"] = "skipped" if answered else "search_papers is off"
                        content = f"Error: {record['error']}"
                    else:
                        try:
                            question = str(call["args"].get("question", "")).strip()
                            answer = await asyncio.to_thread(self.research, question)
                            self._answers[thread_id] = answer
                            answered = True
                            record["passages"] = len(answer.retrieved)
                            content = f"Answered from {len(answer.retrieved)} passages."
                        except Exception as e:  # the model sees the error and can try again
                            record["error"] = f"{type(e).__name__}: {e}"
                            content = f"Error: {e}"
                    record["seconds"] = round(time.perf_counter() - t0, 2)
                    calls.append(record)
                    out.append(ToolMessage(content=content, tool_call_id=call["id"]))
                    continue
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
                "answered": answered,
            }

        def reply(state: AgentState, config) -> dict:
            """search_papers' answer, as the turn's final message for later turns."""
            answer = self._answers[config["configurable"]["thread_id"]]
            text = REFUSED_REPLY if answer.refused else answer.answer
            return {"messages": [AIMessage(text)]}

        def route(state: AgentState) -> str:
            last = state["messages"][-1]
            return "tools" if isinstance(last, AIMessage) and last.tool_calls else END

        def after_tools(state: AgentState) -> str:
            return "reply" if state.get("answered") else "agent"

        g = StateGraph(AgentState)
        g.add_node("agent", agent)
        g.add_node("tools", tools)
        g.add_node("reply", reply)
        g.add_edge(START, "agent")
        g.add_conditional_edges("agent", route, {"tools": "tools", END: END})
        g.add_conditional_edges("tools", after_tools, {"reply": "reply", "agent": "agent"})
        g.add_edge("reply", END)
        self.graph = g.compile()

    async def ask(self, message: str, history: Sequence[tuple[str, str]] = ()) -> AnswerResult:
        """One user turn. history holds the earlier turns as (message, reply) pairs."""
        # The run ID keys this turn's search_papers answer; turns can run concurrently.
        run_id = new_thread()
        config = {"configurable": {"thread_id": run_id}, "recursion_limit": 4 * MAX_TOOL_CALLS}
        earlier = [m for asked, said in history for m in (HumanMessage(asked), AIMessage(said))]
        prior_messages = len(earlier)
        t0 = time.perf_counter()
        state = await self.graph.ainvoke(
            {
                "messages": [*earlier, HumanMessage(message)],
                "tool_calls": 0,
                "answered": False,
            },
            config=config,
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
        calls = state.get("calls", [])
        answer = self._answers.pop(run_id, None)
        if state.get("answered") and answer is not None:
            # search_papers wrote the answer; keep its trace and add the chat model's.
            trace = {
                "tool_calls": calls,
                "standalone": answer.question,
                **answer.trace,
                "chat_llm": {"model": self.llm_id, "usage": usage},
                "seconds": {**answer.trace.get("seconds", {}), "total": seconds},
            }
            answer.question, answer.trace = message, trace
            return answer
        trace = {
            "tool_calls": calls,
            "retrieval": {"strategy": "agent_tools", "hits": state.get("seen", [])},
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
            state.get("seen", []),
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
    if not citations and retrieved:  # metadata and counts have no passages to cite
        warnings.append("the answer cites no passages")
    return AnswerResult(
        question, "agent_tools", answer, False, citations, retrieved, warnings, trace
    )


@asynccontextmanager
async def open_agent(
    config: Config,
    llm: BaseChatModel,
    llm_id: str,
    *,
    transport: str = "stdio",
    corpus=None,
    research: Callable[[str], AnswerResult] | None = None,
):
    """An agent connected to the MCP server: "stdio" starts `research_agent.py mcp` as a
    subprocess; "memory" runs the same server in this process (corpus lets tests pass
    fakes). research backs search_papers (see make_research)."""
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
        agent = ToolAgent(llm, llm_id, client, research)
        await agent.start()
        yield agent


class SyncAgent:
    """The async agent behind a plain function call, for the CLI and the API.

    Keeps one event loop and one MCP connection open for its lifetime."""

    def __init__(self, config: Config, llm: BaseChatModel, llm_id: str, **kwargs):
        self._loop = asyncio.new_event_loop()
        self._cm = open_agent(config, llm, llm_id, **kwargs)
        self.agent: ToolAgent = self._loop.run_until_complete(self._cm.__aenter__())

    def ask(self, message: str, history: Sequence[tuple[str, str]] = ()) -> AnswerResult:
        return self._loop.run_until_complete(self.agent.ask(message, history))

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


def make_research(config: Config, store, emb, search) -> Callable[[str], AnswerResult]:
    """search_papers: the agent_pipeline strategy (retrieval, then the answer step)."""
    from .answer import ask
    from .models import chat_model, model_id

    answer_llm = chat_model(config, "answer")
    agent_llm = chat_model(config, "agent")

    def research(question: str) -> AnswerResult:
        return ask(
            question,
            store=store,
            emb=emb,
            llm=answer_llm,
            llm_id=model_id(config.models.answer),
            top_k=config.retrieval.top_k,
            strategy="agent_pipeline",
            agent_llm=agent_llm,
            search=search,
        )

    return research
