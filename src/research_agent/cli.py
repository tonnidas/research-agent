"""Command-line interface. Commands use config.yaml, .env, and data/ in the repo root."""

from __future__ import annotations

from pathlib import Path

import typer
from dotenv import load_dotenv
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from .checks import check_config, check_data, run_checks
from .config import ConfigError, load_config
from .db import GraphStore, StoreError
from .eval.dataset import DatasetError
from .eval.runner import IMPLEMENTED_STRATEGIES, run_eval
from .ingest.run import (
    CORPUS_STAGES,
    STAGES,
    BuildError,
    build,
    paper_statuses,
    section_kind_counts,
)
from .ingest.run import (
    sync as run_sync,
)
from .models import ModelError, chat_model, embedder
from .retrieval.search import Search
from .workspace import REPO_ROOT, Workspace, current_workspace

app = typer.Typer(
    help="Agentic GraphRAG research assistant over the PDFs in data/corpus/.",
    no_args_is_help=True,
    add_completion=False,
)
console = Console()


API_HOST = "127.0.0.1"
API_PORT = 8000
UI_PORT = 8501


@app.callback()
def _load_env() -> None:
    # Existing environment variables win over both files.
    load_dotenv(REPO_ROOT / ".env", override=False)


def _load_workspace_config(ws: Workspace):
    try:
        return load_config(ws.config_path)
    except ConfigError as e:
        console.print(f"[red]Config error:[/red] {e}")
        raise typer.Exit(code=1) from e


@app.command()
def init(
    rebuild: bool = typer.Option(False, "--rebuild", help="Drop the build cache and rebuild."),
    stage: str | None = typer.Option(
        None,
        "--stage",
        help=f"Rerun one stage and the ones after it: {', '.join(STAGES + CORPUS_STAGES)}.",
    ),
    limit: int | None = typer.Option(None, "--limit", min=1, help="Process only the first N."),
    lightrag: bool = typer.Option(
        False,
        "--lightrag",
        help="Also index the chunks into the LightRAG baseline for eval "
        "(about two extractor LLM calls per chunk).",
    ),
) -> None:
    """Build the graph and index for data/corpus/ (data/ must exist)."""
    ws = current_workspace()
    if stage is not None and stage not in STAGES + CORPUS_STAGES:
        choices = ", ".join(STAGES + CORPUS_STAGES)
        console.print(f"[red]Unknown stage '{stage}'.[/red] Choose from: {choices}.")
        raise typer.Exit(code=1)
    config = _load_workspace_config(ws)
    _preflight(ws, config, allow=("Embedding index",) if rebuild or stage == "embed" else ())
    if not ws.corpus_files():
        console.print(f"No PDFs in {ws.corpus_dir}. Add some and run init again.")
        return

    try:
        with console.status("Building...") as spinner:
            report = build(
                ws,
                config,
                rebuild=rebuild,
                stage=stage,
                limit=limit,
                on_file=lambda key: spinner.update(f"Building {key}"),
            )
    except BuildError as e:
        console.print(f"[red]Build stopped:[/red] {e}")
        console.print("Progress so far is saved; fix the problem and run init again.")
        raise typer.Exit(code=1) from e

    _print_build_report(report)
    if report.failed:
        raise typer.Exit(code=1)
    if lightrag:
        _build_lightrag(ws, config)


def _build_lightrag(ws: Workspace, config) -> None:
    """Index every chunk LightRAG does not have yet into data/lightrag/. Resumable."""
    from .retrieval.lightrag import LightRAGIndex, index_dir

    try:
        index = LightRAGIndex(ws, chat_model(config, "extractor"), embedder(config))
    except (ImportError, ModelError) as e:
        console.print(f"[red]LightRAG: {e}[/red] Install it with: pip install -e '.[lightrag]'")
        raise typer.Exit(code=1) from e
    try:
        console.print(f"LightRAG: indexing {len(index.chunks())} chunks into {index_dir(ws)}...")
        report = index.build()
    finally:
        index.close()
    console.print(
        f"LightRAG done in {report['seconds']} s: {report['calls']} LLM calls, "
        f"{report['input_tokens']} input and {report['output_tokens']} output tokens."
    )


@app.command()
def sync() -> None:
    """Apply corpus changes since the last run."""
    ws = current_workspace()
    config = _load_workspace_config(ws)
    _preflight(ws, config)
    try:
        with console.status("Syncing...") as spinner:
            report = run_sync(ws, config, on_file=lambda key: spinner.update(f"Building {key}"))
    except BuildError as e:
        console.print(f"[red]Sync stopped:[/red] {e}")
        console.print("Progress so far is saved; fix the problem and run sync again.")
        raise typer.Exit(code=1) from e
    _print_build_report(report)
    if report.failed:
        raise typer.Exit(code=1)


def _print_build_report(report) -> None:
    table = Table(show_header=True, header_style="bold")
    table.add_column("Stage")
    table.add_column("Ran", justify="right")
    table.add_column("Skipped (unchanged)", justify="right")
    for name in STAGES:
        table.add_row(name, str(report.ran[name]), str(report.skipped[name]))
    console.print(f"{report.files} file(s) in data/corpus/")
    if report.removed:
        console.print(f"Removed {len(report.removed)} deleted file(s): {', '.join(report.removed)}")
    console.print(table)
    if report.failed:
        console.print("[red]Failed:[/red]")
        for key, message in report.failed:
            console.print(f"- {key}: {message}")
    if report.resolution:
        r = report.resolution
        merged = {k: v for k, v in r.items() if k in ("variant", "abbreviation", "llm")}
        how = ", ".join(f"{n} by {k}" for k, v in merged.items() for n in [v]) or "none"
        console.print(
            f"Resolution: {r['mentions']} extracted names -> {r['entities']} entities "
            f"(merges: {how}; LLM calls {r.get('llm_calls', 0)}); "
            f"{report.papers_written} paper(s) rewritten in the graph"
        )
    if report.graph:
        g = report.graph
        console.print(
            f"Graph: {g['papers']} papers, {g['researchers']} researchers, "
            f"{g['institutions']} institutions, {g['chunks']} chunks, "
            f"{g['authored']} AUTHORED, {g['cites']} CITES, "
            f"{g.get('entities', 0)} extracted entities, "
            f"{g.get('extracted', 0)} extracted relationships"
        )


@app.command()
def status() -> None:
    """Show corpus, build, and chunk status."""
    ws = current_workspace()
    if not ws.data_dir.is_dir():
        console.print(
            f"No {ws.data_dir.name}/ folder. Create it and add PDFs: mkdir -p data/corpus"
        )
        raise typer.Exit(code=1)
    config = _load_workspace_config(ws)
    rows = paper_statuses(ws, config)
    by_state: dict[str, int] = {}
    for r in rows:
        by_state[r.state] = by_state.get(r.state, 0) + 1
    total_chunks = sum(r.chunks or 0 for r in rows if r.state == "built")
    console.print(
        f"Papers: {len(rows)}  "
        + "  ".join(f"{state}: {n}" for state, n in sorted(by_state.items()))
        + f"  |  Chunks: {total_chunks}"
    )
    m = config.models
    console.print(
        f"Models: LLM {m.answer.provider}/{m.answer.model}, "
        f"embeddings {m.embeddings.provider}/{m.embeddings.model}"
    )
    kinds = section_kind_counts(ws)
    if kinds:
        console.print(
            "Chunks by section: " + ", ".join(f"{k} {n}" for k, n in sorted(kinds.items()))
        )

    table = Table(show_header=True, header_style="bold")
    for col in ("Paper", "Title", "Pages", "Sections", "Chunks", "State"):
        table.add_column(col)
    colors = {"built": "green", "failed": "red", "stale": "yellow", "missing": "red"}
    for r in rows:
        state = f"[{colors.get(r.state, 'white')}]{r.state}[/]"
        if r.detail:
            state += f" [dim]({r.detail})[/dim]"
        table.add_row(
            r.paper_id or r.key,
            (r.title[:50] + "...") if len(r.title) > 50 else r.title,
            str(r.pages or ""),
            str(r.sections or ""),
            str(r.chunks if r.chunks is not None else ""),
            state,
        )
    console.print(table)


def _preflight(ws: Workspace, config, *, allow: tuple[str, ...] = (), stderr: bool = False) -> None:
    """Check config, Neo4j, Ollama, keys, and the index before a command does any work.

    On failure: print every check and how to fix it, and stop. allow names checks
    whose failure the command itself fixes (init --stage embed re-embeds).
    """
    out = Console(stderr=True) if stderr else console
    results = [
        check_data(ws.data_dir),
        check_config(ws.config_path, config),
        *run_checks(config),
    ]
    failures = [r for r in results if not r.ok and r.name not in allow]
    if not failures:
        passed = ", ".join(f"{r.name} {r.status}" for r in results)
        out.print(f"[dim]Checks: {passed}[/dim]", highlight=False)
        ws.ensure_subdirs()
        return
    table = Table(show_header=True, header_style="bold")
    for col in ("Check", "Status", "Detail"):
        table.add_column(col)
    style = {"ok": "[green]ok[/green]", "fail": "[red]fail[/red]", "skip": "[dim]skip[/dim]"}
    for r in results:
        table.add_row(r.name, style[r.status], r.detail)
    out.print(table)
    out.print("[bold]How to fix:[/bold]")
    for r in failures:
        out.print(f"- {r.name}: {r.fix}")
    raise typer.Exit(code=1)


@app.command("eval")
def eval_cmd(
    strategies: str = typer.Option(
        ",".join(IMPLEMENTED_STRATEGIES), "--strategies", help="Comma-separated strategies."
    ),
    questions: Path | None = typer.Option(
        None, "--questions", help="Question file (default data/eval/questions.jsonl)."
    ),
    sample: int | None = typer.Option(None, "--sample", min=1, help="Random subset size."),
    extraction_only: bool = typer.Option(
        False, "--extraction-only", help="Score only extraction against gold_edges.jsonl."
    ),
    resume: str | None = typer.Option(
        None, "--resume", help="Run ID to continue, e.g. 20261126T044939Z."
    ),
) -> None:
    """Run the benchmark and write a report."""
    chosen = [s.strip() for s in strategies.split(",") if s.strip()]
    ws = current_workspace()
    config = _load_workspace_config(ws)
    _preflight(ws, config)
    questions_path = questions or ws.data_dir / "eval" / "questions.jsonl"
    lightrag = None
    try:
        if "lightrag" in chosen:
            from .retrieval.lightrag import LightRAGIndex

            lightrag = LightRAGIndex(ws, chat_model(config, "extractor"), embedder(config))
            if not lightrag.is_built():
                console.print(
                    "No LightRAG index yet. Run `python research_agent.py init --lightrag`."
                )
                raise typer.Exit(code=1)
        with GraphStore.connect(config) as store:
            if store.embedding_meta() is None:
                console.print("No embeddings yet. Run init first.")
                raise typer.Exit(code=1)
            with console.status("Evaluating...") as spinner:
                run = run_eval(
                    ws,
                    config,
                    strategies=chosen,
                    questions_path=questions_path,
                    sample=sample,
                    store=store,
                    emb=embedder(config),
                    answer_llm=None if extraction_only else chat_model(config, "answer"),
                    judge_llm=None if extraction_only else chat_model(config, "judge"),
                    agent_llm=chat_model(config, "agent")
                    if {"graph", "hybrid", "agent_pipeline"} & set(chosen)
                    else None,
                    search=None if extraction_only else Search.from_config(config),
                    lightrag=lightrag,
                    on_progress=lambda i, n, label: spinner.update(f"[{i}/{n}] {label}"),
                    extraction_only=extraction_only,
                    resume=ws.data_dir / "eval" / "runs" / resume if resume else None,
                )
    except (StoreError, ModelError, DatasetError, ValueError) as e:
        console.print(f"[red]{e}[/red]")
        raise typer.Exit(code=1) from e
    finally:
        if lightrag is not None:
            lightrag.close()

    table = Table(show_header=True, header_style="bold")
    for col in (
        "Strategy",
        "Recall@5",
        "MRR",
        "Correct",
        "Faithful",
        "Cite acc.",
        "Refusal ok",
        "False refusal",
        "p50 s",
    ):
        table.add_column(col)
    for strategy, v in run.summary.items():
        o = v["overall"]
        keys = (
            "recall_at_5",
            "mrr",
            "correctness",
            "faithfulness",
            "citation_accuracy",
            "correct_refusal",
            "false_refusal",
            "p50_seconds",
        )
        table.add_row(strategy, *("-" if o[k] is None else f"{o[k]:.2f}" for k in keys))
    if run.records:
        console.print(table)
    if run.extraction:
        xt = Table(show_header=True, header_style="bold", title="Extraction")
        for col in ("Type", "Gold", "Extracted", "Precision", "Recall", "F1"):
            xt.add_column(col)
        rows = list(run.extraction["by_type"].items()) + [("all", run.extraction["overall"])]
        for name, v in rows:
            xt.add_row(
                name,
                str(v["gold"]),
                str(v["extracted"]),
                *("-" if v[k] is None else f"{v[k]:.2f}" for k in ("precision", "recall", "f1")),
            )
        console.print(xt)
        d = run.extraction.get("duplicates")
        if d:
            state = "on" if run.extraction.get("resolution_enabled") else "off"
            rate = "-" if d["rate"] is None else f"{d['rate']:.2f}"
            console.print(
                f"Entity resolution {state}: {d['split']} of {d['present']} gold entities "
                f"split across nodes (duplicate rate {rate})"
            )
    for w in run.warnings:
        console.print(f"[yellow]Warning:[/yellow] {escape(w)}", highlight=False)
    console.print(f"Report: {run.run_dir / 'report.md'}")


@app.command()
def mcp() -> None:
    """Run the MCP server over stdio, for MCP clients such as Kiro or Claude Desktop."""
    import sys

    from rich.console import Console as RichConsole

    from .mcp_server import build_server

    # stdout carries the MCP protocol; anything else printed there breaks the client.
    err = RichConsole(stderr=True)
    ws = current_workspace()
    config = _load_workspace_config(ws)
    _preflight(ws, config, stderr=True)
    err.print(f"research_agent MCP server on stdio ({len(ws.corpus_files())} papers)")
    sys.stdout.flush()
    build_server(config).run(transport="stdio", show_banner=False)


@app.command()
def serve() -> None:
    """Start the API and the Streamlit app on 127.0.0.1. Both log to this terminal, each
    line tagged api or ui; Ctrl-C stops both."""
    import os
    import signal
    import subprocess
    import sys
    import threading

    from .ui.client import API_ENV

    ws = current_workspace()
    config = _load_workspace_config(ws)
    _preflight(ws, config)
    for port in (API_PORT, UI_PORT):
        _check_port_free(port)
    _log_to_terminal()
    server, thread = _start_api(ws, config)
    console.print(
        f"API: http://{API_HOST}:{API_PORT} (docs at /docs)\nUI:  http://{API_HOST}:{UI_PORT}"
    )
    app_file = Path(__file__).parent / "ui" / "streamlit_app.py"
    # Streamlit binds every interface unless told otherwise. -P keeps the current
    # directory off sys.path: from the repo root, research_agent.py would shadow the
    # research_agent package.
    cmd = [
        sys.executable, "-P", "-m", "streamlit", "run", str(app_file),
        "--server.address", API_HOST,
        "--server.port", str(UI_PORT),
        "--server.headless", "true",
        "--browser.gatherUsageStats", "false",
    ]  # fmt: skip
    env = {**os.environ, API_ENV: f"http://{API_HOST}:{API_PORT}"}
    ui = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)

    def forward() -> None:
        for line in ui.stdout:
            print(f"[ui] {line}", end="", flush=True)

    threading.Thread(target=forward, name="ui", daemon=True).start()
    code = 0
    try:
        code = ui.wait()
    except KeyboardInterrupt:
        # In a terminal Ctrl-C reaches Streamlit too; a signal sent to this process
        # alone does not, so pass it on and do not wait forever.
        ui.send_signal(signal.SIGINT)
        try:
            ui.wait(timeout=10)
        except subprocess.TimeoutExpired:
            ui.kill()
    finally:
        server.should_exit = True
        thread.join(timeout=15)
    raise typer.Exit(code)


def _check_port_free(port: int) -> None:
    import socket

    with socket.socket() as probe:
        if probe.connect_ex((API_HOST, port)) == 0:
            console.print(f"[red]Port {port} is in use.[/red] Stop the process using it.")
            raise typer.Exit(code=1)


def _log_to_terminal() -> None:
    """The API's logs on this terminal, each line prefixed with its thread name (api)."""
    import logging

    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("[%(threadName)s] %(levelname)s %(message)s"))
    for name in ("uvicorn", "uvicorn.access"):
        logger = logging.getLogger(name)
        logger.handlers = [handler]
        logger.setLevel(logging.INFO)
        logger.propagate = False


def _start_api(ws: Workspace, config):
    """The API on 127.0.0.1:API_PORT in a thread named api. Returns (server, thread).

    Loopback only, with no option to widen it: the API has no login."""
    import threading
    import time

    import uvicorn

    from .api.app import Services, create_app

    # log_config=None keeps the handler from _log_to_terminal.
    server = uvicorn.Server(
        uvicorn.Config(
            create_app(Services(ws, config)),
            host=API_HOST,
            port=API_PORT,
            log_level="info",
            log_config=None,
        )
    )
    thread = threading.Thread(target=server.run, name="api", daemon=True)
    thread.start()
    for _ in range(100):  # up to 10 s
        if server.started:
            return server, thread
        if not thread.is_alive():
            break
        time.sleep(0.1)
    console.print("[red]The API did not start.[/red] See the [api] log above.")
    raise typer.Exit(code=1)
