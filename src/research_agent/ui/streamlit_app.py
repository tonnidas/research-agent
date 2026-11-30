"""Streamlit app: Library, Chat, Explore, Evaluation. Every action is an API call.

Run with `research_agent.py ui`, which binds Streamlit to 127.0.0.1.
"""

from __future__ import annotations

import json

import streamlit as st
import streamlit.components.v1 as components

from research_agent.explore import neighborhood_from_dict, to_html
from research_agent.ui.client import ApiClient, ApiError


def client() -> ApiClient:
    # Tests put a client backed by FastAPI's TestClient into session state.
    if "client" not in st.session_state:
        st.session_state["client"] = ApiClient()
    return st.session_state["client"]


def library(api: ApiClient) -> None:
    st.header("Library")
    health = api.health()
    if not health["ok"]:
        for c in health["checks"]:
            if c["status"] == "fail":
                st.error(f"{c['name']}: {c['detail']}. {c['fix']}")
    uploads = st.file_uploader("Add PDFs", type=["pdf"], accept_multiple_files=True)
    replace = st.checkbox("Replace files with the same name")
    if uploads and st.button("Upload"):
        for f in uploads:
            try:
                out = api.upload(f.name, f.getvalue(), replace=replace)
                st.success(f"Added {out['file']}")
            except ApiError as e:
                st.error(f"{f.name}: {e}")
    col1, col2 = st.columns(2)
    if col1.button("Ingest corpus"):
        try:
            st.session_state["job"] = api.ingest()["id"]
        except ApiError as e:
            st.error(str(e))
    job_id = st.session_state.get("job")
    if job_id:
        col2.button("Refresh progress")
        job = api.job(job_id)
        if job["state"] in ("queued", "running"):
            st.info(
                f"Ingest {job['state']}: {job['files_done']} file(s) done, now {job['current']}"
            )
        elif job["state"] == "failed":
            st.error(f"Ingest failed: {job['error'] or 'see the report'}")
        else:
            report = job["report"] or {}
            st.success(
                f"Ingest done: {report.get('files', 0)} file(s), "
                f"{len(report.get('removed', []))} removed, "
                f"{report.get('papers_written', 0)} paper(s) rewritten in the graph"
            )
    status = api.status()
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


def chat_page(api: ApiClient) -> None:
    """The one shared chat (the CLI's too), loaded from the API's saved history."""
    st.header("Chat")
    if st.button("Archive chat history"):
        archived = api.archive_chat()
        st.toast(f"Archived to data/{archived}" if archived else "No chat history to archive")
    for turn in api.chat_history():
        show_turn(turn)
    message = st.chat_input("Ask about the papers")
    if not message or not message.strip():
        return
    with st.chat_message("user"):
        st.markdown(message)
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                turn = api.chat(message.strip())
            except ApiError as e:
                st.error(str(e))
                return
        show_answer(turn["answer"])


def explore_page(api: ApiClient) -> None:
    st.header("Explore")
    q = st.text_input("Entity")
    hops = st.slider("Hops", 1, 3, 1)
    if not q.strip():
        return
    found = api.search_entities(q.strip())
    entity = found["match"]
    if entity is None:
        names = ", ".join(e["name"] for e in found["others"]) or "none"
        st.warning(f"No entity named {q!r}. Close matches: {names}")
        return
    st.subheader(f"{entity['name']} ({entity['label']})")
    nb = neighborhood_from_dict(api.neighborhood(entity["id"], entity["label"], hops))
    components.html(to_html(nb), height=600, scrolling=True)
    edges = {
        f"{nb.nodes[e.start]['name']} -{e.type}-> {nb.nodes[e.end]['name']}": e for e in nb.edges
    }
    if not edges:
        return
    pick = st.selectbox("Read the evidence for an edge", list(edges))
    edge = edges[pick]
    for cid in edge.chunk_ids[:3]:
        chunk = api.chunk(cid)
        with st.expander(f"{chunk['paper_title']} | p. {chunk['page_start']} ({cid})"):
            st.text(chunk["text"])


def evaluation_page(api: ApiClient) -> None:
    st.header("Evaluation")
    runs = api.eval_runs()
    if not runs:
        st.info("No eval runs yet. Run eval from the CLI.")
        return
    labels = {
        f"{r['id']} ({', '.join(r['strategies'])}, {r['questions']} q)": r["id"] for r in runs
    }
    run = api.eval_run(labels[st.selectbox("Run", list(labels))])
    metrics = [
        "recall_at_5",
        "mrr",
        "correctness",
        "faithfulness",
        "citation_accuracy",
        "correct_refusal",
        "false_refusal",
        "p50_seconds",
        "tokens_per_question",
    ]

    def row(name, m):
        return {"": name, **{k: m.get(k) for k in metrics}}

    st.subheader("By strategy")
    st.dataframe([row(s, v["overall"]) for s, v in run["summary"].items()])
    st.subheader("By question type")
    for s, v in run["summary"].items():
        st.caption(s)
        st.dataframe([row(t, m) for t, m in v.get("by_type", {}).items()])
    if run["warnings"]:
        st.subheader("Warnings")
        for w in run["warnings"]:
            st.caption(w)
    with st.expander("Report"):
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


main()
