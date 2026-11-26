"""Project layout, corpus discovery, and the build manifest.

Everything lives in the repo: config.yaml and .env at the root, and all generated
or local data (PDFs, caches, Neo4j files, eval runs) under data/, which git ignores.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from dataclasses import dataclass
from pathlib import Path

from .config import write_default_config

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = "data"
DATA_SUBDIRS = (
    "corpus",
    "cache/parsed",
    "cache/chunks",
    "cache/metadata",
    "cache/extraction",
    "neo4j",
    "sessions",
    "eval/runs",
    "logs",
)
MANIFEST_VERSION = 1


@dataclass(frozen=True)
class Workspace:
    root: Path

    @property
    def data_dir(self) -> Path:
        return self.root / DATA_DIR

    @property
    def corpus_dir(self) -> Path:
        return self.data_dir / "corpus"

    @property
    def config_path(self) -> Path:
        return self.root / "config.yaml"

    @property
    def manifest_path(self) -> Path:
        return self.data_dir / "manifest.json"

    @property
    def parsed_dir(self) -> Path:
        return self.data_dir / "cache" / "parsed"

    @property
    def chunks_dir(self) -> Path:
        return self.data_dir / "cache" / "chunks"

    @property
    def metadata_dir(self) -> Path:
        return self.data_dir / "cache" / "metadata"

    @property
    def extraction_dir(self) -> Path:
        return self.data_dir / "cache" / "extraction"

    @property
    def sessions_dir(self) -> Path:
        return self.data_dir / "sessions"

    @property
    def is_initialized(self) -> bool:
        return self.data_dir.is_dir() and self.config_path.exists()

    def create(self) -> bool:
        """Create data/ and, if missing, a default config. Returns True if config was new."""
        for sub in DATA_SUBDIRS:
            (self.data_dir / sub).mkdir(parents=True, exist_ok=True)
        if self.config_path.exists():
            return False
        write_default_config(self.config_path)
        return True

    def corpus_files(self) -> list[Path]:
        if not self.corpus_dir.is_dir():
            return []
        return sorted(p for p in self.corpus_dir.rglob("*") if p.suffix.lower() == ".pdf")

    def rel(self, path: Path) -> str:
        """Path relative to data/, e.g. corpus/x.pdf (the manifest's keys)."""
        return path.relative_to(self.data_dir).as_posix()

    def clear_build_cache(self) -> None:
        """Remove the manifest and pipeline caches. Graph data is not touched."""
        self.manifest_path.unlink(missing_ok=True)
        for d in (self.parsed_dir, self.chunks_dir):
            shutil.rmtree(d, ignore_errors=True)
            d.mkdir(parents=True, exist_ok=True)


def current_workspace() -> Workspace:
    """The repo's own layout; commands work from any folder."""
    return Workspace(REPO_ROOT)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def cache_name(paper_id: str) -> str:
    return paper_id.replace(":", "_").replace("/", "_") + ".json"


def write_json_atomic(path: Path, data) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False))
    os.replace(tmp, path)


class Manifest:
    """Per-file content hash and completed pipeline stages.

    Shape: {"version": 1, "papers": {"corpus/x.pdf": {"sha256", "paper_id",
    "stages": {"parse": {"fingerprint", "completed_at"}}, "stats": {...}, "error"}}}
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
