"""Gradio chat demo: cited answers with a collapsible trace. Calls the local API."""

from __future__ import annotations

import json

import gradio as gr

from research_agent.ui.client import ApiClient, ApiError


def format_answer(answer: dict) -> str:
    """Markdown for one answer: text, or the refusal, then numbered sources."""
    if answer["refused"]:
        text = "_The corpus does not support an answer._"
    else:
        text = answer["answer"]
    sources = [
        f"[{c['number']}] {c['paper_title']} | {c['section_title']} | {c['pages']}"
        for c in answer["citations"]
    ]
    if sources:
        text += "\n\n**Sources**\n\n" + "\n".join(f"- {s}" for s in sources)
    return text


def respond(api: ApiClient, message: str, chat: list[dict], session_id: str | None):
    """One chat turn. chat holds what is shown; the API keeps the conversation by session_id."""
    message = (message or "").strip()
    if not message:
        return "", chat, session_id, "{}"
    try:
        answer = api.chat(message, session_id)
    except ApiError as e:
        reply = f"Error: {e}"
        trace = "{}"
    else:
        session_id = answer["session_id"]
        reply = format_answer(answer)
        trace = json.dumps(answer["trace"], indent=2)
    chat = chat + [
        {"role": "user", "content": message},
        {"role": "assistant", "content": reply},
    ]
    return "", chat, session_id, trace


def build(api: ApiClient) -> gr.Blocks:
    with gr.Blocks(title="research_agent", analytics_enabled=False) as demo:
        gr.Markdown("## research_agent\nAsk about the papers in the corpus. Answers cite passages.")
        chatbot = gr.Chatbot(height=500)
        box = gr.Textbox(placeholder="Ask a question", label="Question")
        session = gr.State(None)
        with gr.Accordion("Trace of the last answer", open=False):
            trace = gr.Code(language="json", value="{}")
        clear = gr.Button("New conversation")

        box.submit(
            lambda m, c, sid: respond(api, m, c, sid),
            [box, chatbot, session],
            [box, chatbot, session, trace],
        )
        clear.click(lambda: ([], None, "{}"), None, [chatbot, session, trace])
    return demo


def main(api_url: str, port: int) -> None:
    # Loopback only and no public share link: the API behind this has no login.
    build(ApiClient(api_url)).launch(server_name="127.0.0.1", server_port=port, share=False)
