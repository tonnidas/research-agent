"""Command-line interface. Commands use config.yaml, .env, and data/ in the repo root."""

from __future__ import annotations

import json
from enum import StrEnum
from pathlib import Path

import typer
from dotenv import load_dotenv
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from .answer import ask as answer_question
from .config import ConfigError, load_config
from .db import GraphStore, StoreError
from .doctor import run_checks
from .eval.dataset import DatasetError
from .eval.runner import IMPLEMENTED_STRATEGIES, run_eval
from .models import ModelError, chat_model, embedder, model_id
from .pipeline.run import (
    CORPUS_STAGES,
    STAGES,
    BuildError,
    build,
    paper_statuses,
    section_kind_counts,
)
from .pipeline.run import (
    sync as run_sync,
)
from .retrieval.evidence import pages
from .retrieval.search import Search
from .workspace import REPO_ROOT, Workspace, current_workspace

app = typer.Typer(
    help="Agentic GraphRAG research assistant over the PDFs in data/corpus/.",
    no_args_is_help=True,
    add_completion=False,
)
console = Console()


API_HOST = "127.0.0.1"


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
    load_dotenv(REPO_ROOT / ".env", override=False)


def _not_implemented(milestone: str) -> None:
    console.print(f"[yellow]Not implemented yet ({milestone}).[/yellow]")
    raise typer.Exit(code=2)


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
) -> None:
    """Create data/ and build the graph and index for data/corpus/."""
    ws = current_workspace()
    if stage is not None and stage not in STAGES + CORPUS_STAGES:
        choices = ", ".join(STAGES + CORPUS_STAGES)
        console.print(f"[red]Unknown stage '{stage}'.[/red] Choose from: {choices}.")
        raise typer.Exit(code=1)
    if ws.create():
        console.print(f"Created {ws.config_path}")
    config = _load_workspace_config(ws)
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


@app.command()
def sync() -> None:
    """Apply corpus changes since the last run."""
    ws = current_workspace()
    if not ws.is_initialized:
        console.print("Not initialized. Run init first.")
        raise typer.Exit(code=1)
    config = _load_workspace_config(ws)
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
    if not ws.is_initialized:
        console.print("Not initialized. Run init first.")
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


@app.command()
def doctor() -> None:
    """Check Neo4j, Ollama, models, and API keys."""
    ws = current_workspace()
    config = _load_workspace_config(ws)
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
def chat(
    strategy: Strategy = typer.Option(Strategy.auto, "--strategy"),
) -> None:
    """Start an interactive session."""
    from .chat import COMMANDS, ChatSession, answer_graph, parse_command
    from .explore import write_html

    ws = current_workspace()
    if not ws.is_initialized:
        console.print("Not initialized. Run init first.")
        raise typer.Exit(code=1)
    config = _load_workspace_config(ws)
    try:
        store = GraphStore.connect(config)
    except StoreError as e:
        console.print(f"[red]{e}[/red]")
        raise typer.Exit(code=1) from e
    try:
        if store.embedding_meta() is None:
            console.print("No embeddings yet. Run init first.")
            raise typer.Exit(code=1)
        emb = embedder(config)
        answer_llm = chat_model(config, "answer")
        agent_llm = chat_model(config, "agent")
        search = Search.from_config(config)
    except (StoreError, ModelError) as e:
        store.close()
        console.print(f"[red]{e}[/red]")
        raise typer.Exit(code=1) from e
    except typer.Exit:
        store.close()
        raise

    def ask_fn(question: str, strat: str):
        return answer_question(
            question,
            store=store,
            emb=emb,
            llm=answer_llm,
            llm_id=model_id(config.models.answer),
            top_k=config.retrieval.top_k,
            strategy=strat,
            agent_llm=agent_llm,
            search=search,
        )

    session = ChatSession(ask_fn, agent_llm, ws.sessions_dir, strategy.value)
    console.print(f"Chat ({session.strategy}). Type a question, /help for commands.")

    def saved(path) -> None:
        if path:
            console.print(f"Saved {path}")

    with store:
        while True:
            try:
                line = console.input("[bold]> [/bold]")
            except (EOFError, KeyboardInterrupt):
                console.print()
                saved(session.save())
                return
            if not line.strip():
                continue
            cmd = parse_command(line)
            if cmd is None:
                try:
                    with console.status("Thinking..."):
                        turn = session.ask_question(line.strip())
                except (StoreError, ModelError, ValueError) as e:
                    console.print(f"[red]{e}[/red]")
                    continue
                if turn.standalone != turn.question:
                    console.print(f"[dim]Searching for: {turn.standalone}[/dim]", markup=True)
                _print_answer(turn.result)
                continue
            name, arg = cmd
            last = session.last
            if name == "/exit":
                saved(session.save())
                return
            if name == "/help":
                for text in COMMANDS.values():
                    console.print(text, markup=False)
            elif name == "/strategy":
                if arg not in {s.value for s in Strategy}:
                    console.print(f"Strategies: {', '.join(s.value for s in Strategy)}")
                else:
                    session.strategy = arg
                    console.print(f"Strategy: {arg}")
            elif name == "/new":
                saved(session.new())
                console.print("New session.")
            elif name == "/save":
                if session.turns:
                    saved(session.save())
                else:
                    console.print("Nothing to save.")
            elif last is None:
                console.print("Ask a question first.")
            elif name == "/why":
                console.print_json(json.dumps(last.result.trace))
            elif name == "/sources":
                if not last.result.citations:
                    console.print("The last answer cites no passages.")
                for c in last.result.citations:
                    console.print(
                        f"[bold]{escape(f'[{c.number}]')}[/bold] {escape(c.paper_title)} | "
                        f"{escape(c.section_title)} | {c.pages} [dim]({c.chunk_id})[/dim]"
                    )
                    console.print(c.text, markup=False, highlight=False)
                    console.print()
            elif name == "/graph":
                nb = answer_graph(store, last)
                if nb is None:
                    console.print("The last answer used no graph edges.")
                else:
                    path = Path(arg) if arg else ws.data_dir / "last_answer_graph.html"
                    write_html(nb, path)
                    console.print(f"Wrote {path} ({len(nb.edges)} edges)")
            else:
                console.print(f"Unknown command {name}. /help lists commands.")


@app.command()
def ask(
    question: str = typer.Argument(..., help="The question to answer."),
    strategy: Strategy = typer.Option(Strategy.auto, "--strategy"),
    as_json: bool = typer.Option(False, "--json", help="Print the full structured result."),
    trace: bool = typer.Option(False, "--trace", help="Print the retrieval trace."),
) -> None:
    """Answer one question and exit."""
    ws = current_workspace()
    if not ws.is_initialized:
        console.print("Not initialized. Run init first.")
        raise typer.Exit(code=1)
    config = _load_workspace_config(ws)
    try:
        with GraphStore.connect(config) as store, console.status("Thinking..."):
            if store.embedding_meta() is None:
                console.print("No embeddings yet. Run init first.")
                raise typer.Exit(code=1)
            result = answer_question(
                question,
                store=store,
                emb=embedder(config),
                llm=chat_model(config, "answer"),
                llm_id=model_id(config.models.answer),
                top_k=config.retrieval.top_k,
                strategy=strategy.value,
                agent_llm=chat_model(config, "agent")
                if strategy in (Strategy.graph, Strategy.hybrid, Strategy.auto)
                else None,
                search=Search.from_config(config),
            )
    except (StoreError, ModelError) as e:
        console.print(f"[red]{e}[/red]")
        raise typer.Exit(code=1) from e

    if as_json:
        console.print_json(json.dumps(result.to_dict()))
        return
    _print_answer(result)
    if trace:
        console.print("\n[bold]Trace[/bold]")
        console.print_json(json.dumps(result.trace))


def _print_answer(result) -> None:
    if result.graph_paths:
        console.print("[bold]Graph path[/bold]")
        for p in result.graph_paths:
            console.print(f"  {p}", markup=False, highlight=False)
        console.print()
    if result.refused:
        console.print("[yellow]The corpus does not support an answer.[/yellow]")
        if result.retrieved:
            console.print("Closest passages:")
            for h in result.retrieved[:3]:
                console.print(
                    f"- {h.paper_title} | {h.section_title} | {pages(h)} ({h.id})",
                    markup=False,
                )
        return
    console.print(result.answer, markup=False, highlight=False)
    console.print()
    for c in result.citations:
        snippet = " ".join(c.text.split())[:200]
        console.print(
            f"[bold]{escape(f'[{c.number}]')}[/bold] {escape(c.paper_title)} | "
            f"{escape(c.section_title)} | {c.pages}"
            f" [dim]({c.chunk_id})[/dim]",
            highlight=False,
        )
        console.print(f'    "{snippet}..."', style="dim", markup=False, highlight=False)
    for w in result.warnings:
        console.print(f"[yellow]Warning:[/yellow] {w}")


@app.command()
def explore(
    entity: str = typer.Argument(..., help="Entity name or alias."),
    hops: int = typer.Option(1, "--hops", min=1, max=3),
    html: Path | None = typer.Option(None, "--html", help="Write an interactive graph view."),
) -> None:
    """Show an entity and its neighborhood."""
    from .explore import find_entity, grouped, neighborhood, write_html

    ws = current_workspace()
    if not ws.is_initialized:
        console.print("Not initialized. Run init first.")
        raise typer.Exit(code=1)
    config = _load_workspace_config(ws)
    try:
        with GraphStore.connect(config) as store:
            found, others = find_entity(store.entity_catalog(), entity)
            if found is None:
                console.print(f"No entity named '{escape(entity)}'.")
                if others:
                    console.print(
                        "Did you mean: "
                        + ", ".join(f"{escape(o['name'])} ({o['label']})" for o in others)
                    )
                raise typer.Exit(code=1)
            nb = neighborhood(store, found, hops)
    except StoreError as e:
        console.print(f"[red]{e}[/red]")
        raise typer.Exit(code=1) from e

    c = nb.center
    console.print(f"[bold]{escape(c['name'])}[/bold] ({c['label']}, id {escape(c['id'])})")
    aliases = [a for a in (found.get("aliases") or []) if a != c["name"]]
    if aliases:
        console.print("Aliases: " + escape(", ".join(aliases)))
    if others:
        console.print(
            "[dim]Also named this: "
            + escape(", ".join(f"{o['name']} ({o['label']})" for o in others))
            + "[/dim]"
        )
    for direction, items in grouped(nb).items():
        console.print(f"\n[bold]{escape(direction)}[/bold] ({len(items)})")
        for node, edge in items:
            chunks = f" [dim]({', '.join(edge.chunk_ids[:3])})[/dim]" if edge.chunk_ids else ""
            console.print(f"  {node['label']}: {escape(node['name'])}{chunks}", highlight=False)
            if edge.evidence:
                console.print(
                    f'      "{edge.evidence}"', style="dim", markup=False, highlight=False
                )
    console.print(
        f"\n{len(nb.nodes)} nodes and {len(nb.edges)} relationships within {hops} hop(s)."
    )
    if html:
        write_html(nb, html)
        console.print(f"Wrote {html}")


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
    pending = [s for s in chosen if s not in IMPLEMENTED_STRATEGIES]
    if pending:
        console.print(
            f"[yellow]Not implemented yet: {', '.join(pending)}.[/yellow] "
            f"Available: {', '.join(IMPLEMENTED_STRATEGIES)} (lightrag M11)."
        )
        raise typer.Exit(code=2)
    ws = current_workspace()
    if not ws.is_initialized:
        console.print("Not initialized. Run init first.")
        raise typer.Exit(code=1)
    config = _load_workspace_config(ws)
    questions_path = questions or ws.data_dir / "eval" / "questions.jsonl"
    try:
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
                    if {"graph", "hybrid", "auto"} & set(chosen)
                    else None,
                    search=None if extraction_only else Search.from_config(config),
                    on_progress=lambda i, n, label: spinner.update(f"[{i}/{n}] {label}"),
                    extraction_only=extraction_only,
                    resume=ws.data_dir / "eval" / "runs" / resume if resume else None,
                )
    except (StoreError, ModelError, DatasetError, ValueError) as e:
        console.print(f"[red]{e}[/red]")
        raise typer.Exit(code=1) from e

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
def export(fmt: ExportFormat = typer.Option(ExportFormat.csv, "--format")) -> None:
    """Export the graph to CSV or GraphML."""
    _not_implemented("M13")


@app.command()
def serve(port: int = typer.Option(8000, "--port", min=1, max=65535)) -> None:
    """Start the local FastAPI service on 127.0.0.1."""
    import uvicorn

    from .api.app import Services, create_app

    ws = current_workspace()
    if not ws.is_initialized:
        console.print("Not initialized. Run init first.")
        raise typer.Exit(code=1)
    config = _load_workspace_config(ws)
    # Loopback only, with no option to widen it: the API has no login (spec 2.4).
    console.print(f"API docs: http://{API_HOST}:{port}/docs")
    uvicorn.run(create_app(Services(ws, config)), host=API_HOST, port=port, log_level="info")


@app.command()
def mcp() -> None:
    """Run the MCP server over stdio, for MCP clients such as Kiro or Claude Desktop."""
    import sys

    from rich.console import Console as RichConsole

    from .api.app import Services
    from .mcp_server import build_server

    # stdout carries the MCP protocol; anything else printed there breaks the client.
    err = RichConsole(stderr=True)
    ws = current_workspace()
    if not ws.is_initialized:
        err.print("Not initialized. Run init first.")
        raise typer.Exit(code=1)
    config = _load_workspace_config(ws)
    err.print(f"research_agent MCP server on stdio ({len(ws.corpus_files())} papers)")
    sys.stdout.flush()
    build_server(Services(ws, config)).run(transport="stdio", show_banner=False)


@app.command()
def ui(
    ui_app: UiApp = typer.Option(UiApp.streamlit, "--app"),
    port: int | None = typer.Option(None, "--port", min=1, max=65535),
    api_url: str = typer.Option("http://127.0.0.1:8000", "--api-url"),
) -> None:
    """Start the Streamlit app or the Gradio demo."""
    import os
    import subprocess
    import sys

    from .ui.client import API_ENV, check_api_url

    try:
        api_url = check_api_url(api_url)
    except ValueError as e:
        console.print(f"[red]{e}[/red]")
        raise typer.Exit(code=1) from e
    if ui_app == UiApp.gradio:
        from .ui.gradio_app import main as gradio_main

        port = port or 7860
        console.print(f"Gradio demo: http://{API_HOST}:{port} (API {api_url})")
        gradio_main(api_url, port)
        return
    port = port or 8501
    app_file = Path(__file__).parent / "ui" / "streamlit_app.py"
    console.print(f"Streamlit app: http://{API_HOST}:{port} (API {api_url})")
    # Streamlit binds every interface unless told otherwise.
    cmd = [
        sys.executable, "-m", "streamlit", "run", str(app_file),
        "--server.address", API_HOST,
        "--server.port", str(port),
        "--server.headless", "true",
        "--browser.gatherUsageStats", "false",
    ]  # fmt: skip
    raise typer.Exit(subprocess.call(cmd, env={**os.environ, API_ENV: api_url}))
