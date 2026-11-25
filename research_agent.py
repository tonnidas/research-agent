"""Entry point: python research_agent.py <command>. Run from inside a work directory."""

import sys
from pathlib import Path

# This file shares its name with the package, so put src/ first on the path;
# otherwise "import research_agent" would import this script instead.
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from research_agent.cli import app  # noqa: E402

if __name__ == "__main__":
    app()
