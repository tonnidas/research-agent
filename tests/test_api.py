import json

import pytest
from botocore.exceptions import ClientError
from fastapi.testclient import TestClient

from research_agent.api_server import Services, create_app
from research_agent.core.checks import CheckResult
from research_agent.core.config import Config
from research_agent.core.db import ChunkHit
from research_agent.core.workspace import Workspace
from research_agent.retrieval.answer import AnswerResult, Citation
from research_agent.retrieval.corpus import Corpus

LOCAL = "http://127.0.0.1:8000"


def hit(cid):
    return ChunkHit(cid, f"text of {cid}", "p1", "Title", "Sec", "method", 2, 3, 0.9)


class Store:
    def graph_counts(self):
        return {"papers": 1, "chunks": 1}

    def chunks_by_ids(self, ids):
        return [hit(i) for i in ids if i == "p1:1:0"]

    def entity_catalog(self):
        return [{"label": "Method", "id": "grace", "name": "GRACE", "aliases": ["GRACE"]}]

    def expand_paths(self, label, node_id, max_hops, limit):
        return [
            {
                "nodes": [
                    {"label": "Method", "id": "grace", "name": "GRACE"},
                    {"label": "Dataset", "id": "cora", "name": "Cora"},
                ],
                "rels": [
                    {
                        "type": "EVALUATED_ON",
                        "start": "grace",
                        "end": "cora",
                        "source_chunk_ids": ["p1:1:0"],
                    }
                ],
            }
        ]


class Agent:
    """Fake chat agent: records each (message, history) and answers with one citation."""

    def __init__(self):
        self.calls = []

    def ask(self, message, history):
        self.calls.append((message, list(history)))
        h = hit("p1:1:0")
        cite = Citation(1, h.id, "p1", "Title", "Sec", "pp. 2-3", h.text)
        trace = {"retrieval": {"strategy": "agent_tools", "tool_calls": []}}
        return AnswerResult(
            message, "agent_tools", "GRACE uses Cora [1].", False, [cite], [h], trace=trace
        )


@pytest.fixture
def ws(tmp_path):
    ws = Workspace(tmp_path)
    (tmp_path / "data" / "corpus").mkdir(parents=True)
    ws.data_dir.mkdir(parents=True, exist_ok=True)
    ws.ensure_subdirs()
    return ws


def services(ws, **kw):
    defaults = dict(
        corpus=Corpus(Store(), None, None),
        agent=Agent(),
        checks=lambda c: [CheckResult("Neo4j", "ok", "fake")],
    )
    defaults.update(kw)
    return Services(ws, Config(), **defaults)


def client(svc):
    return TestClient(create_app(svc), base_url=LOCAL)


def test_rejects_non_local_host(ws):
    app = create_app(services(ws))
    assert TestClient(app, base_url="http://evil.example").get("/health").status_code == 400
    assert TestClient(app, base_url=LOCAL).get("/health").status_code == 200
    assert TestClient(app, base_url="http://localhost:8000").get("/health").status_code == 200


def test_corpus_routes_are_gone(ws):
    c = client(services(ws))
    for path in ("/documents", "/ingest"):
        assert c.post(path).status_code in (404, 405)
    assert c.get("/jobs/x").status_code == 404


def test_health_and_status(ws):
    c = client(services(ws))
    body = c.get("/health").json()
    assert body["ok"] is True and body["checks"][0]["name"] == "Neo4j"
    assert c.get("/status").json() == {"papers": [], "graph": {"papers": 1, "chunks": 1}}


def test_chat_shares_one_saved_history_and_archives_it(ws):
    agent = Agent()
    c = client(services(ws, agent=agent))
    assert c.get("/chat").json() == {"turns": []}
    first = c.post("/chat", json={"message": "What is GRACE?"}).json()
    assert first["message"] == "What is GRACE?"
    assert first["answer"]["answer"] == "GRACE uses Cora [1]."
    assert first["answer"]["citations"][0]["chunk_id"] == "p1:1:0"
    c.post("/chat", json={"message": "Which datasets?"})
    # Each turn gets the earlier turns as (message, reply) pairs.
    assert agent.calls == [
        ("What is GRACE?", []),
        ("Which datasets?", [("What is GRACE?", "GRACE uses Cora [1].")]),
    ]
    # A new API (a restart) loads the history, with citations and trace, from disk.
    turns = client(services(ws, agent=Agent())).get("/chat").json()["turns"]
    assert [t["message"] for t in turns] == ["What is GRACE?", "Which datasets?"]
    assert turns[0]["answer"]["citations"][0]["text"] == "text of p1:1:0"
    assert turns[0]["answer"]["trace"]["retrieval"]["strategy"] == "agent_tools"
    archived = c.post("/chat/archive").json()["archived"]
    assert archived.startswith("chat_archive_") and (ws.data_dir / archived).exists()
    assert c.get("/chat").json() == {"turns": []}
    assert c.post("/chat/archive").json() == {"archived": None}
    assert c.post("/chat", json={"message": ""}).status_code == 422


def test_chat_reports_model_errors_as_503_and_saves_nothing(ws):
    class Expired:
        def ask(self, message, history):
            error = {"Error": {"Code": "ExpiredTokenException", "Message": "token expired"}}
            raise ClientError(error, "Converse")

    c = client(services(ws, agent=Expired()))
    r = c.post("/chat", json={"message": "What is GRACE?"})
    assert r.status_code == 503 and "ExpiredTokenException" in r.json()["detail"]
    assert c.get("/chat").json() == {"turns": []}


def test_entities_and_chunks(ws):
    c = client(services(ws))
    found = c.get("/entities/search", params={"q": "grace"}).json()
    assert found["match"]["id"] == "grace"
    nb = c.get("/entities/grace/neighborhood", params={"label": "Method"}).json()
    assert [(e["start"], e["end"]) for e in nb["edges"]] == [("grace", "cora")]
    assert c.get("/entities/nope/neighborhood", params={"label": "Method"}).status_code == 404
    assert c.get("/chunks/p1:1:0").json()["page_start"] == 2
    assert c.get("/chunks/missing").status_code == 404


def test_eval_runs(ws):
    run = ws.data_dir / "eval" / "runs" / "20261126T074227Z"
    run.mkdir(parents=True)
    meta = {"started_at": "2026-11-26T07:42:27+00:00", "questions": 2, "strategies": ["vector"]}
    (run / "summary.json").write_text(
        json.dumps({"meta": {**meta, "models": {"answer": "x"}}, "summary": {}, "warnings": []})
    )
    (run / "results.jsonl").write_text('{"id": "q01"}\n')
    (run / "report.md").write_text("# Eval Report\n")
    c = client(services(ws))
    runs = c.get("/eval/runs").json()
    assert [r["id"] for r in runs] == ["20261126T074227Z"]
    detail = c.get("/eval/runs/20261126T074227Z").json()
    assert detail["results"] == [{"id": "q01"}] and detail["report_md"].startswith("# Eval")
    assert c.get("/eval/runs/..%2F..%2Fconfig").status_code == 404
    assert c.get("/eval/runs/20990101T000000Z").status_code == 404
