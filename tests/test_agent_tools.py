import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from test_corpus import Emb, Store

import research_agent.agent_tools as at
from research_agent.agent_tools import FORCE_ANSWER, MAX_TOOL_CALLS, SEARCH_PAPERS, SyncAgent
from research_agent.retrieval.answer import AnswerResult, Citation
from research_agent.retrieval.corpus import Corpus
from research_agent.retrieval.search import Search


class ScriptedChat:
    """Plays back fixed replies; records the messages each call received."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls = []
        self.tool_names = []

    def bind_tools(self, schemas):
        self.tool_names = [t.name for t in schemas]
        return self

    async def ainvoke(self, messages):
        self.calls.append(messages)
        return self.replies.pop(0)


def tool_call(name, i=1, **args):
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": f"c{i}"}])


@pytest.fixture
def make_agent():
    opened = []

    def unexpected(question):
        raise AssertionError(f"search_papers was not expected: {question}")

    def make(*replies, research=unexpected):
        llm = ScriptedChat(*replies)
        corpus = Corpus(Store(), Emb(), Search())
        agent = SyncAgent(llm, "fake/llm", corpus, research)
        opened.append(agent)
        return agent, llm

    yield make
    for agent in opened:
        agent.close()


def test_searches_then_answers_with_numbered_citations(make_agent):
    agent, llm = make_agent(
        tool_call("search_passages", query="false negatives"),
        AIMessage("ProGCL addresses false negatives [p1:1:0]. It is tested on Cora [p1:5:0]."),
    )
    r = agent.ask("Which problem does ProGCL address?")
    assert "search_passages" in llm.tool_names and "run_cypher" in llm.tool_names
    assert r.answer == "ProGCL addresses false negatives [1]. It is tested on Cora [2]."
    assert [c.chunk_id for c in r.citations] == ["p1:1:0", "p1:5:0"]
    assert r.citations[0].pages == "pp. 2-3" and not r.refused and r.warnings == []
    assert [h.id for h in r.retrieved] == ["p1:1:0", "p1:5:0"]
    call = r.trace["tool_calls"][0]
    assert call["name"] == "search_passages" and call["passages"] == 2
    # The tool result reached the model as a tool message.
    assert any(isinstance(m, ToolMessage) and "p1:1:0" in m.content for m in llm.calls[1])


def test_drops_unknown_citations_and_reads_cited_graph_chunks(make_agent):
    agent, _ = make_agent(
        tool_call("search_passages", query="q"),
        AIMessage("Shown in [p1:2:0]. Also [p9:9:9]."),
    )
    r = agent.ask("q")
    # p1:2:0 was not in the search results, but get_passage confirms it exists.
    assert [c.chunk_id for c in r.citations] == ["p1:2:0"]
    assert r.answer == "Shown in [1]. Also ."
    assert "p9:9:9" in r.warnings[0]


def test_refusal_and_small_talk(make_agent):
    agent, _ = make_agent(
        tool_call("search_passages", query="BLEU on WMT14"),
        AIMessage("NOT_SUPPORTED. The papers do not report BLEU scores."),
        AIMessage("Hi! Ask me about the graph ML papers."),
    )
    refused = agent.ask("What BLEU score does Graphormer get?")
    assert refused.refused and refused.citations == []
    hello = agent.ask("hello")
    assert not hello.refused and hello.warnings == []
    assert hello.trace["tool_calls"] == []


def test_tool_limit_forces_an_answer(make_agent):
    calls = [tool_call("list_papers", i) for i in range(MAX_TOOL_CALLS)]
    agent, llm = make_agent(*calls, AIMessage("NOT_SUPPORTED. Nothing found."))
    r = agent.ask("q")
    assert r.refused
    assert len(r.trace["tool_calls"]) == MAX_TOOL_CALLS
    last = llm.calls[-1][-1]
    assert isinstance(last, HumanMessage) and last.content == FORCE_ANSWER


def test_history_is_passed_in_and_tool_errors_reach_the_model(make_agent):
    agent, llm = make_agent(
        tool_call("get_passage", chunk_id="missing:0:0"),
        AIMessage("NOT_SUPPORTED. That passage does not exist."),
        AIMessage("You asked about a missing passage."),
    )
    first = agent.ask("Read passage missing:0:0")
    assert "error" in first.trace["tool_calls"][0]
    assert any(isinstance(m, ToolMessage) and m.content.startswith("Error") for m in llm.calls[1])
    agent.ask("What did I just ask?", [("Read passage missing:0:0", "No such passage.")])
    assert [(m.type, m.content) for m in llm.calls[-1][1:]] == [
        ("human", "Read passage missing:0:0"),
        ("ai", "No such passage."),
        ("human", "What did I just ask?"),
    ]
    # The agent keeps nothing between turns: without history, it sees only the message.
    llm.replies.append(AIMessage("Hello."))
    agent.ask("hi")
    assert [m.content for m in llm.calls[-1] if m.type == "human"] == ["hi"]


def test_long_tool_results_never_drop_the_question(make_agent, monkeypatch):
    monkeypatch.setattr(at, "HISTORY_TOKENS", 50)  # smaller than one tool result
    agent, llm = make_agent(
        tool_call("search_passages", query="false negatives"),
        AIMessage("ProGCL addresses false negatives [p1:1:0]."),
        AIMessage("It was ProGCL."),
    )
    first = agent.ask("Which problem does ProGCL address?")
    # The second model call of turn 1 still has the question and the tool result.
    turn1 = [m.type for m in llm.calls[1]]
    assert turn1 == ["system", "human", "ai", "tool"]
    agent.ask("Which method was that?", [("Which problem does ProGCL address?", first.answer)])
    # Turn 2 sees turn 1 as a question-and-answer pair, without its tool messages.
    assert [m.type for m in llm.calls[2]] == ["system", "human", "ai", "human"]
    assert not llm.calls[2][2].tool_calls


def test_search_papers_answers_the_turn_without_another_chat_call(make_agent):
    asked = []

    def research(question):
        asked.append(question)
        cite = Citation(1, "p1:5:0", "p1", "Title", "Sec", "p. 5", "BGRL uses WikiCS.")
        trace = {"retrieval": {"strategy": "adaptive"}, "agent": {"tokens": 10}}
        return AnswerResult(
            question, "adaptive", "BGRL uses WikiCS [1].", False, [cite], [], trace=trace
        )

    agent, llm = make_agent(
        tool_call(SEARCH_PAPERS, question="Which datasets does BGRL evaluate on?"),
        AIMessage("You asked about BGRL's datasets."),
        research=research,
    )
    r = agent.ask("Which ones does it use?")
    assert llm.tool_names[0] == SEARCH_PAPERS
    assert asked == ["Which datasets does BGRL evaluate on?"]
    assert r.answer == "BGRL uses WikiCS [1]." and r.question == "Which ones does it use?"
    assert r.trace["standalone"] == "Which datasets does BGRL evaluate on?"
    assert r.trace["tool_calls"][0]["name"] == SEARCH_PAPERS
    assert len(llm.calls) == 1  # the answer came from search_papers, not the chat model
    agent.ask("What did I ask?", [("Which ones does it use?", r.answer)])
    # The next turn sees the search_papers answer as the previous reply.
    assert [m.content for m in llm.calls[1] if m.type == "ai" and not m.tool_calls] == [
        "BGRL uses WikiCS [1]."
    ]
