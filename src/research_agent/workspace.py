"""Work directory layout: corpus/ plus the .research_agent/ state folder."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .config import write_default_config

STATE_DIR = ".research_agent"
STATE_SUBDIRS = (
    "cache/parsed",
    "cache/chunks",
    "cache/metadata",
    "cache/extraction",
    "neo4j",
    "sessions",
    "eval/runs",
    "logs",
)


@dataclass(frozen=True)
class Workspace:
    root: Path

    @property
    def corpus_dir(self) -> Path:
        return self.root / "corpus"

    @property
    def state_dir(self) -> Path:
        return self.root / STATE_DIR

    @property
    def config_path(self) -> Path:
        return self.state_dir / "config.yaml"

    @property
    def is_initialized(self) -> bool:
        return self.config_path.exists()

    def create(self) -> bool:
        """Create the state folder and default config. Returns True if config was new."""
        for sub in STATE_SUBDIRS:
            (self.state_dir / sub).mkdir(parents=True, exist_ok=True)
        if self.config_path.exists():
            return False
        write_default_config(self.config_path)
        return True


def current_workspace() -> Workspace:
    return Workspace(Path.cwd())
