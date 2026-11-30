"""HTTP client for the local API. The UIs hold no logic of their own; they call this."""

from __future__ import annotations

import os
from urllib.parse import urlsplit

import httpx

DEFAULT_API = "http://127.0.0.1:8000"
API_ENV = "RESEARCH_AGENT_API"
LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}


class ApiError(Exception):
    pass


def check_api_url(url: str) -> str:
    """The API has no login, so the UIs only talk to a loopback address."""
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or parts.hostname not in LOCAL_HOSTS:
        raise ValueError(f"API URL must be http://127.0.0.1:<port> or localhost, got {url!r}")
    return url.rstrip("/")


class ApiClient:
    def __init__(self, base_url: str | None = None, http: httpx.Client | None = None):
        """http lets tests pass FastAPI's TestClient, which is an httpx.Client."""
        self.base_url = check_api_url(base_url or os.environ.get(API_ENV, DEFAULT_API))
        # Agent turns make several tool and model calls, so allow a long read.
        timeout = httpx.Timeout(10, read=300)
        self.http = http or httpx.Client(base_url=self.base_url, timeout=timeout)

    def _call(self, method: str, path: str, **kwargs):
        try:
            r = self.http.request(method, path, **kwargs)
        except httpx.HTTPError as e:
            raise ApiError(f"cannot reach the API at {self.base_url}: {e}") from e
        if r.status_code >= 400:
            try:
                detail = r.json().get("detail", r.text)
            except ValueError:
                detail = r.text
            raise ApiError(f"{r.status_code}: {detail}")
        return r.json()

    def health(self) -> dict:
        return self._call("GET", "/health")

    def status(self) -> dict:
        return self._call("GET", "/status")

    def upload(self, name: str, data: bytes, replace: bool = False) -> dict:
        files = {"file": (name, data, "application/pdf")}
        return self._call("POST", "/documents", params={"replace": replace}, files=files)

    def ingest(self) -> dict:
        return self._call("POST", "/ingest")

    def job(self, job_id: str) -> dict:
        return self._call("GET", f"/jobs/{job_id}")

    def chat(self, message: str) -> dict:
        """One chat turn: {"at", "message", "answer"}. The API appends it to the history."""
        return self._call("POST", "/chat", json={"message": message})

    def chat_history(self) -> list[dict]:
        return self._call("GET", "/chat")["turns"]

    def archive_chat(self) -> str | None:
        return self._call("POST", "/chat/archive")["archived"]

    def search_entities(self, q: str) -> dict:
        return self._call("GET", "/entities/search", params={"q": q})

    def neighborhood(self, entity_id: str, label: str, hops: int = 1) -> dict:
        return self._call(
            "GET", f"/entities/{entity_id}/neighborhood", params={"label": label, "hops": hops}
        )

    def chunk(self, chunk_id: str) -> dict:
        return self._call("GET", f"/chunks/{chunk_id}")

    def eval_runs(self) -> list[dict]:
        return self._call("GET", "/eval/runs")

    def eval_run(self, run_id: str) -> dict:
        return self._call("GET", f"/eval/runs/{run_id}")
