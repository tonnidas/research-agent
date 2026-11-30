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


def summary_lines(summary: dict) -> list[str]:
    """The Results by Strategy table; the eval command prints it too."""
    header = ["Strategy", "Questions"] + [label for _, label in METRIC_COLUMNS]
    return _table(header, _metric_rows([(s, v["overall"]) for s, v in summary.items()]))


def extraction_line(extraction: dict) -> str:
    o = extraction["overall"]
    return (
        f"Extraction: precision {_fmt(o['precision'])}, recall {_fmt(o['recall'])}, "
        f"F1 {_fmt(o['f1'])}"
    )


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


EXTRACTION_EXAMPLES = 15


def _extraction_lines(extraction: dict, meta: dict) -> list[str]:
    lines = [
        "",
        "## Extraction",
        "",
        f"Gold edges from `{meta['gold_edges_file']}` for papers "
        f"{', '.join(extraction['papers'])}. Precision assumes the gold set is complete "
        "for each covered paper and relationship type.",
        "",
    ]
    rows = [
        [
            t,
            str(v["gold"]),
            str(v["extracted"]),
            _fmt(v["precision"]),
            _fmt(v["recall"]),
            _fmt(v["f1"]),
        ]
        for t, v in extraction["by_type"].items()
    ]
    o = extraction["overall"]
    rows.append(
        [
            "**all**",
            str(o["gold"]),
            str(o["extracted"]),
            _fmt(o["precision"]),
            _fmt(o["recall"]),
            _fmt(o["f1"]),
        ]
    )
    lines += _table(["Type", "Gold", "Extracted", "Precision", "Recall", "F1"], rows)
    d = extraction.get("duplicates")
    if d:
        state = "on" if extraction.get("resolution_enabled") else "off"
        lines += [
            "",
            f"**Entity resolution ({state}):** {d['split']} of {d['present']} gold entities "
            f"found in the graph are split across more than one node "
            f"(duplicate rate {_fmt(d['rate'])}; {d['gold_entities']} gold entities in total).",
        ]
        if d["examples"]:
            lines += ["", "### Split Entities", ""]
            lines += [
                f"- {x['label']}: {', '.join(x['nodes'])}"
                for x in d["examples"][:EXTRACTION_EXAMPLES]
            ]
    fps = extraction["false_positives"][:EXTRACTION_EXAMPLES]
    fns = extraction["false_negatives"][:EXTRACTION_EXAMPLES]
    if fps:
        lines += ["", "### Extracted but Not in Gold", ""]
        lines += [f"- {e['paper_id']} {e['type']}: {e['source']} -> {e['target']}" for e in fps]
    if fns:
        lines += ["", "### In Gold but Not Extracted", ""]
        lines += [f"- {g['paper_id']} {g['type']}: {g['source']} -> {g['target']}" for g in fns]
    return lines


def render_report(
    meta: dict,
    summary: dict,
    records: list[dict],
    warnings: list[str],
    extraction: dict | None = None,
) -> str:
    header = ["Strategy", "Questions"] + [label for _, label in METRIC_COLUMNS]
    lines = [
        f"# Eval Report {meta['started_at']}",
        "",
        f"- **Questions:** {meta['questions']} from `{meta['questions_file']}`",
        f"- **Corpus:** {meta['papers']} papers, chunking {meta['chunking']}",
        f"- **Models:** answer `{meta['models']['answer']}`, judge `{meta['models']['judge']}`, "
        f"extractor `{meta['models']['extractor']}`, "
        f"embeddings `{meta['models']['embeddings']}`",
        f"- **Retrieval:** top_k {meta['top_k']}; Recall@5 and MRR use the retrieved ranking",
    ]
    if records:
        lines += ["", "## Results by Strategy", ""] + summary_lines(summary)
        for strategy, v in summary.items():
            lines += ["", f"## Results by Question Type: {strategy}", ""]
            lines += _table(["Type"] + header[1:], _metric_rows(list(v["by_type"].items())))

    if extraction:
        lines += _extraction_lines(extraction, meta)
    if warnings:
        lines += ["", "## Warnings", ""] + [f"- {w}" for w in warnings]
    if records:
        lines += _failure_lines(records)
    return "\n".join(lines).rstrip() + "\n"


def _failure_lines(records: list[dict]) -> list[str]:
    lines = ["", "## Largest Failures", ""]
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
    return lines
