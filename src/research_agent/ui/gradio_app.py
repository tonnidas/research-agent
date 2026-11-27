"""Gradio chat demo: cited answers with a collapsible trace. Calls the local API."""

from __future__ import annotations

import json

import gradio as gr

from research_agent.ui.client import ApiClient, ApiError

STRATEGIES = ["agent_pipeline", "hybrid", "vector", "graph"]


def format_answer(answer: dict) -> str:
    """Markdown for one answer: text, or the refusal, then numbered sources."""
    if answer["refused"]:
        text = "_The corpus does not support an answer._"
    else:
        text = answer["answer"]
    if answer["standalone"] != answer["question"]:
        text = f"_Searched for: {answer['standalone']}_\n\n{text}"
    sources = [
        f"[{c['number']}] {c['paper_title']} | {c['section_title']} | {c['pages']}"
        for c in answer["citations"]
    ]
    if sources:
        text += "\n\n**Sources**\n\n" + "\n".join(f"- {s}" for s in sources)
    return text


def respond(api: ApiClient, message: str, chat: list[dict], turns: list[dict], strategy: str):
    """One chat turn. chat holds what is shown; turns holds standalone Q&A for rewriting."""
    message = (message or "").strip()
    if not message:
        return "", chat, turns, "{}"
    try:
        answer = api.ask(message, strategy, turns)
    except ApiError as e:
        return (
            "",
            chat
            + [
                {"role": "user", "content": message},
                {"role": "assistant", "content": f"Error: {e}"},
            ],
            turns,
            "{}",
        )
    chat = chat + [
        {"role": "user", "content": message},
        {"role": "assistant", "content": format_answer(answer)},
    ]
    turns = turns + [{"question": answer["standalone"], "answer": answer["answer"]}]
    return "", chat, turns, json.dumps(answer["trace"], indent=2)


def build(api: ApiClient) -> gr.Blocks:
    with gr.Blocks(title="research_agent", analytics_enabled=False) as demo:
        gr.Markdown("## research_agent\nAsk about the papers in the corpus. Answers cite passages.")
        strategy = gr.Dropdown(STRATEGIES, value="agent_pipeline", label="Strategy")
        chatbot = gr.Chatbot(height=500)
        box = gr.Textbox(placeholder="Ask a question", label="Question")
        turns = gr.State([])
        with gr.Accordion("Trace of the last answer", open=False):
            trace = gr.Code(language="json", value="{}")
        clear = gr.Button("New conversation")

        box.submit(
            lambda m, c, t, s: respond(api, m, c, t, s),
            [box, chatbot, turns, strategy],
            [box, chatbot, turns, trace],
        )
        clear.click(lambda: ([], [], "{}"), None, [chatbot, turns, trace])
    return demo


def main(api_url: str, port: int) -> None:
    # Loopback only and no public share link: the API behind this has no login.
    build(ApiClient(api_url)).launch(server_name="127.0.0.1", server_port=port, share=False)
