"""Streamlit app: Library, Chat, Explore, Evaluation. Every action is an API call.

Run with `research_agent.py serve`, which binds Streamlit to 127.0.0.1.
"""

from __future__ import annotations

import html
import json

import httpx
import streamlit as st
import streamlit.components.v1 as components
from pyvis.network import Network

from research_agent.core.config import API_HOST, API_PORT

COLORS = {
    "Paper": "#4e79a7",
    "Method": "#f28e2b",
    "Dataset": "#59a14f",
    "Problem": "#e15759",
    "Concept": "#b07aa1",
    "Researcher": "#9c755f",
    "Institution": "#bab0ac",
}


class ApiError(Exception):
    pass


def client() -> httpx.Client:
    # Tests put FastAPI's TestClient (an httpx.Client) into session state.
    if "client" not in st.session_state:
        # Agent turns make several tool and model calls, so allow a long read.
        timeout = httpx.Timeout(10, read=300)
        base_url = f"http://{API_HOST}:{API_PORT}"
        st.session_state["client"] = httpx.Client(base_url=base_url, timeout=timeout)
    return st.session_state["client"]


def call(api: httpx.Client, method: str, path: str, **kwargs):
    """One API request; a failure raises ApiError with the API's detail."""
    try:
        r = api.request(method, path, **kwargs)
    except httpx.HTTPError as e:
        raise ApiError(f"cannot reach the API at {api.base_url}: {e}") from e
    if r.status_code >= 400:
        try:
            detail = r.json().get("detail", r.text)
        except ValueError:
            detail = r.text
        raise ApiError(f"{r.status_code}: {detail}")
    return r.json()


def library(api: httpx.Client) -> None:
    st.header("Library")
    health = call(api, "GET", "/health")
    if not health["ok"]:
        for c in health["checks"]:
            if c["status"] == "fail":
                st.error(f"{c['name']}: {c['detail']}. {c['fix']}")
    st.caption(
        "To add or remove papers, change data/corpus/ and run: python research_agent.py ingest"
    )
    status = call(api, "GET", "/status")
    st.caption(", ".join(f"{k} {v}" for k, v in status["graph"].items()))
    st.dataframe(
        [
            {
                "File": p["key"],
                "Title": p["title"],
                "Pages": p["pages"],
                "Chunks": p["chunks"],
                "State": p["state"],
                "Detail": p["detail"],
            }
            for p in status["papers"]
        ],
        width="stretch",
    )


def show_answer(answer: dict) -> None:
    """One agent reply: its tool calls, the answer or refusal, sources, and trace."""
    for call in answer["trace"].get("tool_calls", []):
        args = ", ".join(f"{k}={v!r}" for k, v in call["args"].items())
        st.caption(f"{call['name']}({args})")
    if answer["refused"]:
        st.warning("The corpus does not support an answer.")
    else:
        st.markdown(answer["answer"])
    for w in answer["warnings"]:
        st.caption(f"Warning: {w}")
    for c in answer["citations"]:
        title = f"[{c['number']}] {c['paper_title']} | {c['section_title']} | {c['pages']}"
        with st.expander(title):
            st.text(c["text"])
            st.caption(c["chunk_id"])
    with st.expander("Trace"):
        st.json(answer["trace"])


def show_turn(turn: dict) -> None:
    with st.chat_message("user"):
        st.markdown(turn["message"])
    with st.chat_message("assistant"):
        show_answer(turn["answer"])


def chat_page(api: httpx.Client) -> None:
    """The one shared chat, loaded from the API's saved history."""
    st.header("Chat")
    if st.button("Archive chat history"):
        archived = call(api, "POST", "/chat/archive")["archived"]
        st.toast(f"Archived to data/{archived}" if archived else "No chat history to archive")
    for turn in call(api, "GET", "/chat")["turns"]:
        show_turn(turn)
    message = st.chat_input("Ask about the papers")
    if not message or not message.strip():
        return
    with st.chat_message("user"):
        st.markdown(message)
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                turn = call(api, "POST", "/chat", json={"message": message.strip()})
            except ApiError as e:
                st.error(str(e))
                return
        show_answer(turn["answer"])


def to_html(nb: dict) -> str:
    """An interactive graph of a neighborhood (the API's /entities/{id}/neighborhood)."""
    net = Network(height="800px", width="100%", directed=True, cdn_resources="in_line")
    for n in nb["nodes"]:
        net.add_node(
            n["id"],
            label=n["name"][:40],
            title=f"{n['label']}: {n['name']}",
            color=COLORS.get(n["label"], "#999999"),
            size=30 if n["id"] == nb["center"]["id"] else 15,
        )
    for e in nb["edges"]:
        tooltip = e["type"]
        if e["evidence"]:
            tooltip += f"\n{e['evidence']}\n({', '.join(e['chunk_ids'][:3])})"
        net.add_edge(e["start"], e["end"], label=e["type"], title=html.escape(tooltip))
    net.toggle_physics(True)
    return net.generate_html()


def explore_page(api: httpx.Client) -> None:
    st.header("Explore")
    q = st.text_input("Entity")
    hops = st.slider("Hops", 1, 3, 1)
    if not q.strip():
        return
    found = call(api, "GET", "/entities/search", params={"q": q.strip()})
    entity = found["match"]
    if entity is None:
        names = ", ".join(e["name"] for e in found["others"]) or "none"
        st.warning(f"No entity named {q!r}. Close matches: {names}")
        return
    st.subheader(f"{entity['name']} ({entity['label']})")
    params = {"label": entity["label"], "hops": hops}
    nb = call(api, "GET", f"/entities/{entity['id']}/neighborhood", params=params)
    components.html(to_html(nb), height=600, scrolling=True)
    names = {n["id"]: n["name"] for n in nb["nodes"]}
    edges = {f"{names[e['start']]} -{e['type']}-> {names[e['end']]}": e for e in nb["edges"]}
    if not edges:
        return
    pick = st.selectbox("Read the evidence for an edge", list(edges))
    edge = edges[pick]
    for cid in edge["chunk_ids"][:3]:
        chunk = call(api, "GET", f"/chunks/{cid}")
        with st.expander(f"{chunk['paper_title']} | p. {chunk['page_start']} ({cid})"):
            st.text(chunk["text"])


def evaluation_page(api: httpx.Client) -> None:
    st.header("Evaluation")
    runs = call(api, "GET", "/eval/runs")
    if not runs:
        st.info("No eval runs yet. Run eval from the CLI.")
        return
    labels = {
        f"{r['id']} ({', '.join(r['strategies'])}, {r['questions']} q)": r["id"] for r in runs
    }
    run = call(api, "GET", f"/eval/runs/{labels[st.selectbox('Run', list(labels))]}")
    # The report has the per-strategy and per-type tables, warnings, and failures.
    st.markdown(run["report_md"])
    with st.expander("Run settings"):
        st.code(json.dumps(run["meta"], indent=2), language="json")


PAGES = {
    "Library": library,
    "Chat": chat_page,
    "Explore": explore_page,
    "Evaluation": evaluation_page,
}


def main() -> None:
    st.set_page_config(page_title="research_agent", layout="wide")
    page = st.sidebar.radio("Page", list(PAGES))
    api = client()
    try:
        PAGES[page](api)
    except ApiError as e:
        st.error(str(e))


# streamlit run executes this file as __main__; tests import call without running it.
if __name__ == "__main__":
    main()
