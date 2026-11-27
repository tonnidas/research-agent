"""Streamlit app: Library, Ask, Explore, Evaluation. Every action is an API call.

Run with `research_agent.py ui`, which binds Streamlit to 127.0.0.1.
"""

from __future__ import annotations

import json

import streamlit as st
import streamlit.components.v1 as components

from research_agent.explore import Neighborhood, neighborhood_from_dict, to_html
from research_agent.ui.client import ApiClient, ApiError

STRATEGIES = ["agent_pipeline", "hybrid", "vector", "graph"]


def client() -> ApiClient:
    # Tests put a client backed by FastAPI's TestClient into session state.
    if "client" not in st.session_state:
        st.session_state["client"] = ApiClient()
    return st.session_state["client"]


def answer_subgraph(api: ApiClient, answer: dict) -> Neighborhood | None:
    """Edges around the answer's matched entities that its retrieved passages support."""
    linked = answer["trace"].get("retrieval", {}).get("linked_entities", [])
    used = {c["id"] for c in answer["retrieved"]}
    merged = None
    for item in linked:
        label, _, name = item.partition(":")
        found = api.search_entities(name)["match"]
        if not found or found["label"] != label:
            continue
        nb = neighborhood_from_dict(api.neighborhood(found["id"], label))
        if merged is None:
            merged = Neighborhood(nb.center, {}, [])
        merged.nodes.setdefault(nb.center["id"], nb.center)
        for e in nb.edges:
            if used & set(e.chunk_ids):
                merged.nodes.setdefault(e.start, nb.nodes[e.start])
                merged.nodes.setdefault(e.end, nb.nodes[e.end])
                merged.edges.append(e)
    return merged if merged and merged.edges else None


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
    if col1.button("Sync corpus"):
        try:
            st.session_state["job"] = api.sync()["id"]
        except ApiError as e:
            st.error(str(e))
    job_id = st.session_state.get("job")
    if job_id:
        col2.button("Refresh progress")
        job = api.job(job_id)
        if job["state"] in ("queued", "running"):
            st.info(f"Sync {job['state']}: {job['files_done']} file(s) done, now {job['current']}")
        elif job["state"] == "failed":
            st.error(f"Sync failed: {job['error'] or 'see the report'}")
        else:
            report = job["report"] or {}
            st.success(
                f"Sync done: {report.get('files', 0)} file(s), "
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


def ask_page(api: ApiClient) -> None:
    st.header("Ask")
    history = st.session_state.setdefault("history", [])
    strategy = st.selectbox("Strategy", STRATEGIES)
    question = st.text_input("Question")
    cols = st.columns(2)
    if cols[1].button("New conversation"):
        history.clear()
        st.session_state.pop("answer", None)
    if cols[0].button("Ask") and question.strip():
        with st.spinner("Thinking..."):
            try:
                answer = api.ask(question.strip(), strategy, history)
            except ApiError as e:
                st.error(str(e))
                return
        st.session_state["answer"] = answer
        history.append({"question": answer["standalone"], "answer": answer["answer"]})
    answer = st.session_state.get("answer")
    if not answer:
        return
    if answer["standalone"] != answer["question"]:
        st.caption(f"Searched for: {answer['standalone']}")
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
    if answer["graph_paths"]:
        with st.expander("Graph paths"):
            for p in answer["graph_paths"]:
                st.text(p)
    nb = answer_subgraph(api, answer)
    if nb is not None:
        with st.expander(f"Subgraph used ({len(nb.edges)} edges)"):
            components.html(to_html(nb), height=600, scrolling=True)
    with st.expander("Trace"):
        st.json(answer["trace"])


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
    "Ask": ask_page,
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
