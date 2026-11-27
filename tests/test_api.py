import json
import threading
import time

import pytest
from conftest import FakeLLM
from fastapi.testclient import TestClient

from research_agent.api.app import Services, create_app
from research_agent.config import Config
from research_agent.db import ChunkHit
from research_agent.doctor import CheckResult
from research_agent.pipeline.run import BuildReport
from research_agent.retrieval.search import Search
from research_agent.workspace import Workspace

LOCAL = "http://127.0.0.1:8000"
PDF = b"%PDF-1.4\n%fake\n"


def hit(cid):
    return ChunkHit(cid, f"text of {cid}", "p1", "Title", "Sec", "method", 2, 3, 0.9)


class Store:
    def __init__(self):
        self.queries = []

    def graph_counts(self):
        return {"papers": 1, "chunks": 1}

    def vector_search(self, vector, k):
        return [hit("p1:1:0")]

    def text_search(self, query, k):
        self.queries.append(query)
        return [hit("p1:1:0")]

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


class Emb:
    id = "fake/embedder"

    def embed_query(self, text):
        return [0.0]


class Rewriter:
    def with_structured_output(self, schema, method=None):
        class Bound:
            def invoke(self, messages):
                return schema(question="Which datasets does GRACE use?")

        return Bound()


@pytest.fixture
def ws(tmp_path):
    ws = Workspace(tmp_path)
    (tmp_path / "data" / "corpus").mkdir(parents=True)
    ws.data_dir.mkdir(parents=True, exist_ok=True)
    ws.ensure_subdirs()
    return ws


def services(ws, **kw):
    defaults = dict(
        store=Store(),
        emb=Emb(),
        answer_llm=FakeLLM("GRACE uses Cora [1]."),
        agent_llm=Rewriter(),
        search=Search(),
        checks=lambda c: [CheckResult("Neo4j", "ok", "fake")],
        sync=lambda ws, config, on_file: BuildReport(files=0),
    )
    defaults.update(kw)
    return Services(ws, Config(), **defaults)


def client(svc):
    return TestClient(create_app(svc), base_url=LOCAL)


def test_rejects_non_local_host_and_foreign_origin(ws):
    app = create_app(services(ws))
    assert TestClient(app, base_url="http://evil.example").get("/health").status_code == 403
    c = TestClient(app, base_url=LOCAL)
    assert c.get("/health").status_code == 200
    assert c.get("/health", headers={"Origin": "https://evil.example"}).status_code == 403
    assert c.get("/health", headers={"Origin": "http://localhost:8501"}).status_code == 200


def test_health_and_status(ws):
    c = client(services(ws))
    body = c.get("/health").json()
    assert body["ok"] is True and body["checks"][0]["name"] == "Neo4j"
    assert c.get("/status").json() == {"papers": [], "graph": {"papers": 1, "chunks": 1}}


def test_upload_validates_and_does_not_overwrite_by_default(ws):
    c = client(services(ws))
    ok = c.post("/documents", files={"file": ("2101.00001.pdf", PDF, "application/pdf")})
    assert ok.status_code == 201
    assert ok.json() == {"file": "corpus/2101.00001.pdf", "bytes": len(PDF), "replaced": False}
    assert (ws.corpus_dir / "2101.00001.pdf").read_bytes() == PDF
    again = c.post("/documents", files={"file": ("2101.00001.pdf", PDF, "application/pdf")})
    assert again.status_code == 409
    replaced = c.post(
        "/documents?replace=true", files={"file": ("2101.00001.pdf", PDF, "application/pdf")}
    )
    assert replaced.json()["replaced"] is True
    bad_name = c.post("/documents", files={"file": ("../../x.pdf", PDF, "application/pdf")})
    assert bad_name.status_code == 201  # the directory part is dropped
    assert (ws.corpus_dir / "x.pdf").exists()
    assert c.post("/documents", files={"file": ("a b.pdf", PDF)}).status_code == 422
    assert c.post("/documents", files={"file": ("x.txt", PDF)}).status_code == 422
    assert c.post("/documents", files={"file": ("y.pdf", b"hello")}).status_code == 422


def test_sync_runs_in_the_background_one_at_a_time(ws):
    release = threading.Event()

    def slow_sync(ws, config, on_file):
        on_file("corpus/a.pdf")
        release.wait(5)
        return BuildReport(files=1)

    c = client(services(ws, sync=slow_sync))
    job = c.post("/sync").json()
    assert job["state"] in ("queued", "running")
    assert c.post("/sync").status_code == 409
    release.set()
    for _ in range(50):
        status = c.get(f"/jobs/{job['id']}").json()
        if status["state"] == "done":
            break
        time.sleep(0.05)
    assert status["state"] == "done" and status["files_done"] == 1
    assert status["report"]["files"] == 1
    assert c.get("/jobs/nope").status_code == 404


def test_failed_sync_reports_the_error(ws):
    def broken(ws, config, on_file):
        raise RuntimeError("neo4j down")

    c = client(services(ws, sync=broken))
    job_id = c.post("/sync").json()["id"]
    for _ in range(50):
        status = c.get(f"/jobs/{job_id}").json()
        if status["state"] == "failed":
            break
        time.sleep(0.05)
    assert status["error"] == "RuntimeError: neo4j down"


def test_ask_rewrites_follow_ups_and_matches_the_cli_json(ws):
    store = Store()
    c = client(services(ws, store=store))
    body = c.post(
        "/ask",
        json={
            "question": "Which datasets does it use?",
            "strategy": "vector",
            "history": [{"question": "What is GRACE?", "answer": "A contrastive method [1]."}],
        },
    ).json()
    assert body["question"] == "Which datasets does it use?"
    assert body["standalone"] == "Which datasets does GRACE use?"
    assert store.queries == ["Which datasets does GRACE use?"]
    assert body["citations"][0]["chunk_id"] == "p1:1:0"
    assert body["trace"]["rewrite"]["original"] == "Which datasets does it use?"
    assert c.post("/ask", json={"question": ""}).status_code == 422
    assert c.post("/ask", json={"question": "x", "strategy": "lightrag"}).status_code == 422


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
