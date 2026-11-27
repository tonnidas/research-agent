"""Runs the benchmark for each strategy and writes results, a report, and a judge sample."""

from __future__ import annotations

import json
import random
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from langchain_core.language_models import BaseChatModel

from ..answer import ask
from ..config import Config
from ..db import GraphStore
from ..models import Embedder, model_id
from ..retrieval.search import Search
from ..workspace import Workspace
from .dataset import Question, load_questions, resolve_gold
from .extraction import duplicate_rate, load_gold_edges, score_extraction
from .judge import judge_answer
from .metrics import mean, percentile, recall_at_k, reciprocal_rank
from .report import render_report

IMPLEMENTED_STRATEGIES = ("vector", "graph", "hybrid", "agent_pipeline", "agent_tools")
RECALL_K = 5
JUDGE_SAMPLE_SIZE = 20
SEED = 0


@dataclass
class EvalRun:
    run_dir: Path
    records: list[dict]
    summary: dict
    warnings: list[str] = field(default_factory=list)
    extraction: dict | None = None


def _load_chunks(ws: Workspace) -> dict[str, list[dict]]:
    by_paper: dict[str, list[dict]] = {}
    for path in sorted(ws.chunks_dir.glob("*.json")):
        for c in json.loads(path.read_text()):
            by_paper.setdefault(c["paper_id"], []).append(c)
    return by_paper


def _evaluate_one(q: Question, strategy: str, chunks_by_paper, deps) -> dict:
    t0 = time.perf_counter()
    if strategy == "agent_tools":
        # Each question gets a fresh session, so no history carries over.
        result = deps["tool_agent"]().ask(q.question)
    else:
        result = ask(
            q.question,
            store=deps["store"],
            emb=deps["emb"],
            llm=deps["answer_llm"],
            llm_id=deps["answer_id"],
            top_k=deps["top_k"],
            strategy=strategy,
            agent_llm=deps.get("agent_llm"),
            search=deps.get("search"),
        )
    answer_seconds = time.perf_counter() - t0
    retrieved = [h.id for h in result.retrieved]
    gold, missing = resolve_gold(q, chunks_by_paper)
    usage = result.trace.get("llm", {}).get("usage", {})
    # agent_pipeline also spends tokens on classifying and checking evidence.
    agent_tokens = result.trace.get("agent", {}).get("tokens", 0)
    tokens = (usage.get("total_tokens") or 0) + agent_tokens or None

    record = {
        "id": q.id,
        "type": q.type,
        "strategy": strategy,
        "question": q.question,
        "reference": q.answer,
        "answerable": q.answerable,
        "refused": result.refused,
        "answer": result.answer,
        "citations": [c.chunk_id for c in result.citations],
        "retrieved": retrieved,
        "gold_chunks": [sorted(ids) for ids in gold],
        "unresolved_gold": [ev.model_dump() for ev in missing],
        "recall_at_5": recall_at_k(retrieved, gold, RECALL_K) if q.answerable else None,
        "mrr": reciprocal_rank(retrieved, gold) if q.answerable else None,
        "correctness": None,
        "faithfulness": None,
        "citation_accuracy": None,
        "judgment": None,
        "judge_error": None,
        "seconds": round(answer_seconds, 2),
        "tokens": tokens,
        "graph_paths": result.graph_paths,
        "warnings": result.warnings,
    }
    if q.answerable and result.refused:
        record["correctness"] = 0.0
    elif q.answerable:
        try:
            j = judge_answer(
                deps["judge_llm"], q.question, q.answer, result.answer, result.retrieved
            )
            record.update(
                correctness=j.correctness,
                faithfulness=j.faithfulness,
                citation_accuracy=j.citation_accuracy,
                judgment=j.to_dict(),
            )
        except Exception as e:  # a judge failure must not lose the answer
            record["judge_error"] = f"{type(e).__name__}: {e}"
    return record


def summarize(records: list[dict]) -> dict:
    def block(rows: list[dict]) -> dict:
        answerable = [r for r in rows if r["answerable"]]
        unanswerable = [r for r in rows if not r["answerable"]]
        return {
            "questions": len(rows),
            "recall_at_5": mean(r["recall_at_5"] for r in answerable),
            "mrr": mean(r["mrr"] for r in answerable),
            "correctness": mean(r["correctness"] for r in answerable),
            "faithfulness": mean(r["faithfulness"] for r in answerable),
            "citation_accuracy": mean(r["citation_accuracy"] for r in answerable),
            "correct_refusal": mean(float(r["refused"]) for r in unanswerable),
            "false_refusal": mean(float(r["refused"]) for r in answerable),
            "p50_seconds": percentile([r["seconds"] for r in rows], 50),
            "p95_seconds": percentile([r["seconds"] for r in rows], 95),
            "tokens_per_question": mean(r["tokens"] for r in rows),
            "judge_errors": sum(1 for r in rows if r["judge_error"]),
        }

    summary: dict = {}
    for strategy in sorted({r["strategy"] for r in records}):
        rows = [r for r in records if r["strategy"] == strategy]
        summary[strategy] = {
            "overall": block(rows),
            "by_type": {
                t: block([r for r in rows if r["type"] == t])
                for t in sorted({r["type"] for r in rows})
            },
        }
    return summary


def _judge_sample(records: list[dict]) -> list[dict]:
    items = []
    for r in records:
        for s in (r["judgment"] or {}).get("sentences", []):
            items.append(
                {
                    "question_id": r["id"],
                    "strategy": r["strategy"],
                    "sentence": s["sentence"],
                    "cited_chunks": [
                        r["retrieved"][n - 1] for n in s["cited"] if 0 < n <= len(r["retrieved"])
                    ],
                    "judge_supported": s["supported"],
                    "judge_supporting_citations": s["supporting"],
                    "human_agrees": None,
                }
            )
    rng = random.Random(SEED)
    return rng.sample(items, min(JUDGE_SAMPLE_SIZE, len(items)))


def run_eval(
    ws: Workspace,
    config: Config,
    *,
    strategies: list[str],
    questions_path: Path,
    sample: int | None,
    store: GraphStore,
    emb: Embedder,
    answer_llm: BaseChatModel,
    judge_llm: BaseChatModel | None,
    agent_llm: BaseChatModel | None = None,
    search: Search | None = None,
    on_progress: Callable[[int, int, str], None] | None = None,
    gold_edges_path: Path | None = None,
    extraction_only: bool = False,
    resume: Path | None = None,
) -> EvalRun:
    """Evaluate each question with each strategy and write a run directory.

    resume continues an interrupted run: pairs already in its results.jsonl are kept
    and only the missing ones are evaluated.
    """
    unknown = [s for s in strategies if s not in IMPLEMENTED_STRATEGIES]
    if unknown:
        raise ValueError(
            f"strategies not implemented yet: {', '.join(unknown)} "
            f"(available: {', '.join(IMPLEMENTED_STRATEGIES)})"
        )
    if extraction_only:
        strategies = []
    gold_edges_path = gold_edges_path or ws.data_dir / "eval" / "gold_edges.jsonl"
    if extraction_only and not gold_edges_path.exists():
        raise ValueError(f"{gold_edges_path} does not exist")
    questions = load_questions(questions_path) if strategies else []
    if sample is not None and sample < len(questions):
        questions = random.Random(SEED).sample(questions, sample)
    chunks_by_paper = _load_chunks(ws)

    deps = {
        "store": store,
        "emb": emb,
        "answer_llm": answer_llm,
        "answer_id": model_id(config.models.answer),
        "judge_llm": judge_llm,
        "agent_llm": agent_llm,
        "search": search,
        "top_k": config.retrieval.top_k,
    }
    # agent_tools talks to the MCP server in memory, over the same store and search.
    opened: list = []

    def tool_agent():
        if not opened:
            from ..agent_tools import SyncAgent
            from ..tools import Corpus

            opened.append(
                SyncAgent(
                    config,
                    agent_llm,
                    model_id(config.models.agent),
                    transport="memory",
                    corpus=Corpus(store, emb, search or Search()),
                )
            )
        return opened[0]

    deps["tool_agent"] = tool_agent
    started = datetime.now(UTC)
    records = []
    if resume is not None:
        run_dir = resume
        if not (run_dir / "results.jsonl").exists():
            raise ValueError(f"{run_dir} has no results.jsonl to resume")
        for line in (run_dir / "results.jsonl").read_text().splitlines():
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:  # a line cut off when the run was killed
                continue
    else:
        base = ws.data_dir / "eval" / "runs" / started.strftime("%Y%m%dT%H%M%SZ")
        run_dir, n = base, 1
        while run_dir.exists():  # two runs in the same second
            run_dir, n = base.with_name(f"{base.name}-{n}"), n + 1
        run_dir.mkdir(parents=True)

    wanted = {(s, q.id) for s in strategies for q in questions}
    records = [r for r in records if (r["strategy"], r["id"]) in wanted]
    done = {(r["strategy"], r["id"]) for r in records}
    total = len(questions) * len(strategies)
    # Rewrite the kept records, so a cut-off last line does not stay in the file.
    try:
        with (run_dir / "results.jsonl").open("w") as out:
            for r in records:
                out.write(json.dumps(r, ensure_ascii=False) + "\n")
            out.flush()
            for strategy in strategies:
                for q in questions:
                    if (strategy, q.id) in done:
                        continue
                    if on_progress:
                        on_progress(len(records) + 1, total, f"{strategy} {q.id}")
                    record = _evaluate_one(q, strategy, chunks_by_paper, deps)
                    records.append(record)
                    out.write(json.dumps(record, ensure_ascii=False) + "\n")
                    out.flush()
    finally:
        for agent in opened:
            agent.close()

    summary = summarize(records)
    extraction = None
    if gold_edges_path.exists():
        gold_edges = load_gold_edges(gold_edges_path)
        extraction = score_extraction(gold_edges, store.extracted_edges())
        extraction["duplicates"] = duplicate_rate(gold_edges, store.entities())
        extraction["resolution_enabled"] = config.resolution.enabled
    warnings = []
    if records and config.models.judge == config.models.answer:
        warnings.append(
            "The judge uses the same model as the answer step, which can bias scores upward. "
            "Set models.judge to a different model when possible."
        )
    unresolved = sorted(
        {(r["id"], ev["paper_id"], ev["quote"]) for r in records for ev in r["unresolved_gold"]}
    )
    for qid, pid, quote in unresolved:
        warnings.append(f'{qid}: gold quote not found in any {pid} chunk: "{quote}"')

    sample_rows = _judge_sample(records)
    with (run_dir / "judge_sample.jsonl").open("w") as f:
        for row in sample_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    meta = {
        "started_at": started.isoformat(timespec="seconds"),
        "resumed": resume is not None,
        "finished_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "questions_file": str(questions_path),
        "questions": len(questions),
        "strategies": strategies,
        "papers": len(chunks_by_paper),
        "models": {role: model_id(ref) for role, ref in config.models.roles().items()},
        "top_k": config.retrieval.top_k,
        "retrieval": config.retrieval.model_dump(),
        "chunking": config.chunking.model_dump(),
        "gold_edges_file": str(gold_edges_path) if extraction else None,
    }
    (run_dir / "summary.json").write_text(
        json.dumps(
            {"meta": meta, "summary": summary, "extraction": extraction, "warnings": warnings},
            indent=2,
        )
    )
    (run_dir / "report.md").write_text(render_report(meta, summary, records, warnings, extraction))
    return EvalRun(run_dir, records, summary, warnings, extraction)
