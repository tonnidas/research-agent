"""Command-line interface. Every command runs from inside a work directory."""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path

import typer
from dotenv import load_dotenv
from rich.console import Console
from rich.table import Table

from .config import ConfigError, load_config
from .doctor import run_checks
from .workspace import current_workspace

REPO_ROOT = Path(__file__).resolve().parents[2]

app = typer.Typer(
    help="Agentic GraphRAG research assistant. Run commands from inside a work directory.",
    no_args_is_help=True,
    add_completion=False,
)
console = Console()


class Strategy(StrEnum):
    vector = "vector"
    graph = "graph"
    hybrid = "hybrid"
    auto = "auto"


class ExportFormat(StrEnum):
    csv = "csv"
    graphml = "graphml"


class UiApp(StrEnum):
    streamlit = "streamlit"
    gradio = "gradio"


@app.callback()
def _load_env() -> None:
    # Existing environment variables win over both files.
    load_dotenv(Path.cwd() / ".env", override=False)
    load_dotenv(REPO_ROOT / ".env", override=False)


def _not_implemented(milestone: str) -> None:
    console.print(f"[yellow]Not implemented yet ({milestone}).[/yellow]")
    raise typer.Exit(code=2)


@app.command()
def init(
    rebuild: bool = typer.Option(False, "--rebuild", help="Drop all state and rebuild."),
    stage: str | None = typer.Option(None, "--stage", help="Rerun one pipeline stage."),
    limit: int | None = typer.Option(None, "--limit", help="Process only the first N papers."),
) -> None:
    """Create .research_agent/ and build the graph and index for corpus/."""
    ws = current_workspace()
    if not ws.corpus_dir.is_dir():
        console.print(f"[red]No corpus/ folder in {ws.root}.[/red] Create it and add PDFs.")
        raise typer.Exit(code=1)
    created = ws.create()
    if created:
        console.print(f"Created {ws.config_path}")
    else:
        console.print(f"Using existing {ws.config_path}")
    _not_implemented("pipeline starts in M1")


@app.command()
def sync() -> None:
    """Apply corpus changes since the last run."""
    _not_implemented("M12")


@app.command()
def status() -> None:
    """Show corpus, graph, and model status."""
    _not_implemented("M1")


@app.command()
def doctor() -> None:
    """Check Neo4j, Ollama, models, and API keys."""
    ws = current_workspace()
    try:
        config = load_config(ws.config_path)
    except ConfigError as e:
        console.print(f"[red]Config error:[/red] {e}")
        raise typer.Exit(code=1) from e

    source = str(ws.config_path) if ws.is_initialized else "defaults (no config.yaml yet)"
    console.print(f"Config: {source}")

    results = run_checks(config)
    table = Table(show_header=True, header_style="bold")
    table.add_column("Check")
    table.add_column("Status")
    table.add_column("Detail")
    style = {"ok": "[green]ok[/green]", "fail": "[red]fail[/red]", "skip": "[dim]skip[/dim]"}
    for r in results:
        table.add_row(r.name, style[r.status], r.detail)
    console.print(table)

    failures = [r for r in results if not r.ok]
    if failures:
        console.print("\n[bold]How to fix:[/bold]")
        for r in failures:
            console.print(f"- {r.name}: {r.fix}")
        raise typer.Exit(code=1)
    console.print("\n[green]All checks passed.[/green]")


@app.command()
def chat() -> None:
    """Start an interactive session."""
    _not_implemented("M10")


@app.command()
def ask(
    question: str = typer.Argument(..., help="The question to answer."),
    strategy: Strategy = typer.Option(Strategy.auto, "--strategy"),
    as_json: bool = typer.Option(False, "--json", help="Print the full structured result."),
    trace: bool = typer.Option(False, "--trace", help="Print the retrieval trace."),
) -> None:
    """Answer one question and exit."""
    _not_implemented("M2")


@app.command()
def explore(
    entity: str = typer.Argument(..., help="Entity name or alias."),
    hops: int = typer.Option(1, "--hops", min=1),
    html: Path | None = typer.Option(None, "--html", help="Write an interactive graph view."),
) -> None:
    """Show an entity and its neighborhood."""
    _not_implemented("M7")


@app.command("eval")
def eval_cmd(
    strategies: str = typer.Option("vector,graph,hybrid,auto", "--strategies"),
    questions: Path | None = typer.Option(None, "--questions"),
    sample: int | None = typer.Option(None, "--sample"),
) -> None:
    """Run the benchmark and write a report."""
    _not_implemented("M3")


@app.command()
def export(fmt: ExportFormat = typer.Option(ExportFormat.csv, "--format")) -> None:
    """Export the graph to CSV or GraphML."""
    _not_implemented("M12")


@app.command()
def serve(port: int = typer.Option(8000, "--port")) -> None:
    """Start the local FastAPI service on 127.0.0.1."""
    _not_implemented("M13")


@app.command()
def ui(
    ui_app: UiApp = typer.Option(UiApp.streamlit, "--app"),
    port: int | None = typer.Option(None, "--port"),
    api_url: str = typer.Option("http://127.0.0.1:8000", "--api-url"),
) -> None:
    """Start the Streamlit app or the Gradio demo."""
    _not_implemented("M13")
