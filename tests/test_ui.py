import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest
from test_api import LOCAL, services

from research_agent.api.app import create_app
from research_agent.ui import gradio_app
from research_agent.ui.client import ApiClient, ApiError, check_api_url
from research_agent.workspace import Workspace

APP = str(Path(__file__).parents[1] / "src" / "research_agent" / "ui" / "streamlit_app.py")


@pytest.fixture
def ws(tmp_path):
    ws = Workspace(tmp_path)
    (tmp_path / "data" / "corpus").mkdir(parents=True)
    ws.data_dir.mkdir(parents=True, exist_ok=True)
    ws.ensure_subdirs()
    run = ws.data_dir / "eval" / "runs" / "20261126T074227Z"
    run.mkdir(parents=True)
    summary = {
        "meta": {"started_at": "x", "questions": 1, "strategies": ["vector"], "models": {}},
        "summary": {"vector": {"overall": {"correctness": 0.9}, "by_type": {}}},
        "warnings": [],
    }
    (run / "summary.json").write_text(json.dumps(summary))
    return ws


@pytest.fixture
def api(ws):
    return ApiClient(LOCAL, http=TestClient(create_app(services(ws)), base_url=LOCAL))


def app_with(api) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=30)
    at.session_state["client"] = api
    return at.run()


def test_api_url_must_be_loopback():
    assert check_api_url("http://127.0.0.1:8000/") == "http://127.0.0.1:8000"
    assert check_api_url("http://localhost:9000") == "http://localhost:9000"
    for bad in ("http://10.0.0.5:8000", "http://example.com", "file:///etc/passwd"):
        with pytest.raises(ValueError):
            check_api_url(bad)


def test_client_raises_api_errors(api):
    with pytest.raises(ApiError, match="404"):
        api.chunk("missing")


def test_library_page_lists_papers_and_starts_sync(api):
    at = app_with(api)
    assert not at.exception
    assert at.header[0].value == "Library"
    sync = next(b for b in at.button if b.label == "Sync corpus")
    sync.click().run()
    assert not at.exception
    assert "job" in at.session_state


def test_chat_page_loads_the_history_and_archives_it(api):
    at = app_with(api)
    at.sidebar.radio[0].set_value("Chat").run()
    at.chat_input[0].set_value("Which datasets does GRACE use?").run()
    assert not at.exception
    assert any("GRACE uses Cora" in m.value for m in at.markdown)
    assert any(e.label.startswith("[1] Title") for e in at.expander)
    # A fresh page (a refresh) shows the saved turn without asking again.
    again = app_with(api)
    again.sidebar.radio[0].set_value("Chat").run()
    assert any("Which datasets does GRACE use?" in m.value for m in again.markdown)
    assert any("GRACE uses Cora" in m.value for m in again.markdown)
    next(b for b in again.button if b.label == "Archive chat history").click().run()
    assert not again.exception
    assert api.chat_history() == []


def test_explore_page_finds_entity_and_reads_evidence(api):
    at = app_with(api)
    at.sidebar.radio[0].set_value("Explore").run()
    at.text_input[0].input("GRACE").run()
    assert not at.exception
    assert at.subheader[0].value == "GRACE (Method)"
    assert at.selectbox[0].value == "GRACE -EVALUATED_ON-> Cora"


def test_evaluation_page_shows_runs(api):
    at = app_with(api)
    at.sidebar.radio[0].set_value("Evaluation").run()
    assert not at.exception
    assert at.selectbox[0].value.startswith("20261126T074227Z")


def test_gradio_explore_finds_entity_and_reads_evidence(api):
    heading, graph, edge, edges = gradio_app.explore(api, "GRACE", 1)
    assert heading.startswith("### GRACE (Method)")
    assert "<iframe srcdoc=" in graph
    assert edge["value"] == "GRACE -EVALUATED_ON-> Cora"
    text = gradio_app.evidence(api, edge["value"], edges)
    assert "p1:1:0" in text and "text of p1:1:0" in text
    missing, _, _, none = gradio_app.explore(api, "Nope", 1)
    assert missing.startswith("No entity named") and none == {}
    gradio_app.build(api)  # the Blocks layout builds without launching
