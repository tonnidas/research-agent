"""The build manifest: per-file content hash and completed ingest stages, in data/manifest.json."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from ..core.workspace import write_json_atomic

MANIFEST_VERSION = 1


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def cache_name(paper_id: str) -> str:
    return paper_id.replace(":", "_").replace("/", "_") + ".json"


class Manifest:
    """Per-file content hash and completed ingest stages.

    Shape: {"version": 1, "papers": {"corpus/x.pdf": {"sha256", "paper_id",
    "stages": {"parse": {"fingerprint"}}, "stats": {...}, "error"}}}
    """

    def __init__(self, path: Path, data: dict | None = None):
        self.path = path
        self.data = data or {"version": MANIFEST_VERSION, "papers": {}}

    @classmethod
    def load(cls, path: Path) -> Manifest:
        if not path.exists():
            return cls(path)
        data = json.loads(path.read_text())
        if data.get("version") != MANIFEST_VERSION:
            raise ValueError(f"{path}: unsupported manifest version {data.get('version')}")
        return cls(path, data)

    @property
    def papers(self) -> dict[str, dict]:
        return self.data["papers"]

    def entry(self, key: str, sha256: str) -> dict:
        """Return the entry for a file, resetting it if the file content changed."""
        entry = self.papers.get(key)
        if entry is None or entry.get("sha256") != sha256:
            entry = {"sha256": sha256, "paper_id": None, "stages": {}, "stats": {}, "error": None}
            self.papers[key] = entry
        return entry

    def save(self) -> None:
        write_json_atomic(self.path, self.data)
