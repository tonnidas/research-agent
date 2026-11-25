"""Markdown report for one eval run."""

from __future__ import annotations

METRIC_COLUMNS = [
    ("recall_at_5", "Recall@5"),
    ("mrr", "MRR"),
    ("correctness", "Correctness"),
    ("faithfulness", "Faithfulness"),
    ("citation_accuracy", "Citation acc."),
    ("correct_refusal", "Correct refusal"),
    ("false_refusal", "False refusal"),
    ("p50_seconds", "p50 s"),
    ("p95_seconds", "p95 s"),
    ("tokens_per_question", "Tokens/q"),
]
FAILURES_SHOWN = 10


def _fmt(value) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.2f}" if value < 100 else f"{value:.0f}"
    return str(value)


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return lines


def _metric_rows(label_rows: list[tuple[str, dict]]) -> list[list[str]]:
    return [
        [label, str(block["questions"])] + [_fmt(block[key]) for key, _ in METRIC_COLUMNS]
        for label, block in label_rows
    ]


def _failures(records: list[dict]) -> list[dict]:
    def badness(r: dict) -> tuple:
        if not r["answerable"]:
            return (0.0 if not r["refused"] else 2.0, 0.0)
        return (
            r["correctness"] if r["correctness"] is not None else 1.0,
            r["recall_at_5"] if r["recall_at_5"] is not None else 1.0,
        )

    bad = [r for r in records if badness(r) < (1.0, 1.0)]
    return sorted(bad, key=badness)[:FAILURES_SHOWN]


def render_report(meta: dict, summary: dict, records: list[dict], warnings: list[str]) -> str:
    header = ["Strategy", "Questions"] + [label for _, label in METRIC_COLUMNS]
    lines = [
        f"# Eval Report {meta['started_at']}",
        "",
        f"- **Questions:** {meta['questions']} from `{meta['questions_file']}`",
        f"- **Corpus:** {meta['papers']} papers, chunking {meta['chunking']}",
        f"- **Models:** answer `{meta['models']['answer']}`, judge `{meta['models']['judge']}`, "
        f"embeddings `{meta['models']['embeddings']}`",
        f"- **Retrieval:** top_k {meta['top_k']}; Recall@5 and MRR use the retrieved ranking",
        "",
        "## Results by Strategy",
        "",
    ]
    lines += _table(header, _metric_rows([(s, v["overall"]) for s, v in summary.items()]))
    for strategy, v in summary.items():
        lines += ["", f"## Results by Question Type: {strategy}", ""]
        type_header = ["Type"] + header[1:]
        lines += _table(type_header, _metric_rows(list(v["by_type"].items())))

    lines += [
        "",
        "## Judge Agreement",
        "",
        "Not reviewed yet. Set `human_agrees` to true or false for each line in "
        "`judge_sample.jsonl` next to this report.",
    ]
    if warnings:
        lines += ["", "## Warnings", ""] + [f"- {w}" for w in warnings]

    lines += ["", "## Largest Failures", ""]
    failures = _failures(records)
    if not failures:
        lines.append("None.")
    for r in failures:
        lines += [
            f"### {r['id']} ({r['type']}, {r['strategy']})",
            "",
            f"- **Question:** {r['question']}",
            f"- **Reference:** {r['reference'] or '(unanswerable)'}",
            f"- **Scores:** correctness {_fmt(r['correctness'])}, "
            f"Recall@5 {_fmt(r['recall_at_5'])}, refused {r['refused']}",
            f"- **Answer:** {(r['answer'] or '(refused)')[:400]}",
            f"- **Top retrieved:** {', '.join(r['retrieved'][:3])}",
            "",
        ]
    errors = [r for r in records if r["judge_error"]]
    if errors:
        lines += ["## Judge Errors", ""] + [f"- {r['id']}: {r['judge_error']}" for r in errors]
    return "\n".join(lines).rstrip() + "\n"
