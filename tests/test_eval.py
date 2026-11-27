import json

import pytest
from conftest import FakeLLM, FakeMessage
from test_answer import loaded_store

from research_agent.config import Config, ModelRef
from research_agent.eval.dataset import DatasetError, Question, load_questions, resolve_gold
from research_agent.eval.judge import _Verdict, judge_answer, split_sentences
from research_agent.eval.metrics import mean, percentile, recall_at_k, reciprocal_rank
from research_agent.eval.runner import run_eval, summarize
from research_agent.workspace import Workspace, write_json_atomic


def q(**kw):
    base = {
        "id": "q1",
        "type": "lookup",
        "question": "Q?",
        "answer": "A",
        "gold_evidence": [{"paper_id": "p1", "quote": "two views"}],
    }
    return {**base, **kw}


def write_questions(path, rows):
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return path


def test_load_questions_validates(tmp_path):
    good = write_questions(
        tmp_path / "q.jsonl",
        [q(), q(id="q2", type="unanswerable", answerable=False, answer="", gold_evidence=[])],
    )
    assert [x.id for x in load_questions(good)] == ["q1", "q2"]

    for bad in (
        [q(), q()],  # duplicate id
        [q(gold_evidence=[])],  # answerable without evidence
        [q(type="unanswerable")],  # unanswerable type but answerable
        [q(type="trivia")],  # unknown type
    ):
        with pytest.raises(DatasetError):
            load_questions(write_questions(tmp_path / "bad.jsonl", bad))


def test_resolve_gold_ignores_whitespace_and_case():
    question = Question.model_validate(
        q(
            gold_evidence=[
                {"paper_id": "p1", "quote": "Two   VIEWS"},
                {"paper_id": "p1", "quote": "not in any chunk"},
            ]
        )
    )
    chunks = {"p1": [{"id": "p1:0:0", "text": "builds two\nviews of a graph"}]}
    resolved, missing = resolve_gold(question, chunks)
    assert resolved == [{"p1:0:0"}]
    assert [m.quote for m in missing] == ["not in any chunk"]


def test_retrieval_metrics():
    gold = [{"a"}, {"b", "c"}]
    assert recall_at_k(["x", "c", "y"], gold, 5) == 0.5
    assert recall_at_k(["x", "y", "z", "w", "v", "a"], gold, 5) == 0.0
    assert reciprocal_rank(["x", "c"], gold) == 0.5
    assert reciprocal_rank(["x"], gold) == 0.0
    assert recall_at_k(["a"], [], 5) is None


def test_summary_metrics():
    assert mean([1, None, 0]) == 0.5
    assert mean([None]) is None
    assert percentile([5, 1, 3, 2, 4], 50) == 3
    assert percentile([5, 1, 3, 2, 4], 95) == 5


def test_split_sentences_tracks_citations():
    got = split_sentences("GRACE drops edges [1]. It masks features [2, 3].\n* Also uses Cora [1]")
    assert got == [
        ("GRACE drops edges [1].", [1]),
        ("It masks features [2, 3].", [2, 3]),
        ("Also uses Cora [1]", [1]),
    ]


class FakeStructured:
    def __init__(self, verdict):
        self.verdict = verdict

    def invoke(self, messages):
        return self.verdict


class FakeJudge(FakeLLM):
    def __init__(self, verdict: _Verdict):
        super().__init__("")
        self.verdict = verdict

    def with_structured_output(self, schema, method=None):
        return FakeStructured(self.verdict)


def verdict(correctness=1.0, sentences=None):
    return _Verdict.model_validate({"correctness": correctness, "sentences": sentences or []})


def test_judge_scores_only_own_citations():
    judge = FakeJudge(
        verdict(
            0.6,
            [
                {"index": 0, "supported": True, "supporting_citations": [1, 2]},
                {"index": 1, "supported": False, "supporting_citations": []},
            ],
        )
    )
    j = judge_answer(judge, "Q", "ref", "Cora is used [1]. It is fast [3].", [])
    assert j.correctness == 0.5  # snapped to 0, 0.5, or 1
    assert j.sentences[0].supporting == [1]  # 2 was not cited by that sentence
    assert j.faithfulness == 0.5
    assert j.citation_accuracy == 0.5  # 1 of 2 citations supports its sentence


def test_run_eval_end_to_end(tmp_path, fake_store, fake_embedder):
    ws = Workspace(tmp_path)
    ws.data_dir.mkdir(parents=True, exist_ok=True)
    ws.ensure_subdirs()
    store = loaded_store(fake_store, fake_embedder)
    write_json_atomic(
        ws.chunks_dir / "p1.json",
        [
            {"id": cid, "paper_id": "p1", "text": c["text"]}
            for cid, c in ((r[0]["id"], r[0]) for r in store.chunks["p1"])
        ],
    )
    questions = write_questions(
        tmp_path / "q.jsonl",
        [
            q(
                id="a1",
                question="Which datasets evaluate GRACE?",
                gold_evidence=[{"paper_id": "p1", "quote": "evaluated on Cora"}],
            ),
            q(
                id="u1",
                type="unanswerable",
                answerable=False,
                answer="",
                gold_evidence=[],
                question="What BLEU score on WMT14?",
            ),
        ],
    )
    answer_llm = FakeLLM("GRACE is evaluated on Cora [1].")
    judge = FakeJudge(verdict(1.0, [{"index": 0, "supported": True, "supporting_citations": [1]}]))
    config = Config()
    run = run_eval(
        ws,
        config,
        strategies=["vector"],
        questions_path=questions,
        sample=None,
        store=store,
        emb=fake_embedder,
        answer_llm=answer_llm,
        judge_llm=judge,
    )

    overall = run.summary["vector"]["overall"]
    assert overall["questions"] == 2
    assert overall["correctness"] == 1.0
    assert overall["citation_accuracy"] == 1.0
    assert overall["recall_at_5"] == 1.0
    assert overall["correct_refusal"] == 0.0  # the fake LLM never refuses
    assert (run.run_dir / "report.md").read_text().startswith("# Eval Report")
    assert len((run.run_dir / "results.jsonl").read_text().splitlines()) == 2
    sample = [json.loads(x) for x in (run.run_dir / "judge_sample.jsonl").read_text().splitlines()]
    assert sample and sample[0]["human_agrees"] is None
    assert any("same model" in w for w in run.warnings)

    config.models.judge = ModelRef(provider="ollama", model="other")
    run2 = run_eval(
        ws,
        config,
        strategies=["vector"],
        questions_path=questions,
        sample=1,
        store=store,
        emb=fake_embedder,
        answer_llm=answer_llm,
        judge_llm=judge,
    )
    assert run2.summary["vector"]["overall"]["questions"] == 1
    assert not any("same model" in w for w in run2.warnings)

    # Resume: keep the first result, drop a cut-off line, evaluate only the missing one.
    results = run.run_dir / "results.jsonl"
    first = results.read_text().splitlines()[0]
    results.write_text(first + '\n{"id": "u1", "strat')
    calls = len(answer_llm.calls)
    run3 = run_eval(
        ws,
        config,
        strategies=["vector"],
        questions_path=questions,
        sample=None,
        store=store,
        emb=fake_embedder,
        answer_llm=answer_llm,
        judge_llm=judge,
        resume=run.run_dir,
    )
    assert run3.run_dir == run.run_dir
    assert len(answer_llm.calls) == calls + 1
    lines = [json.loads(x) for x in results.read_text().splitlines()]
    assert [r["id"] for r in lines] == ["a1", "u1"]
    assert run3.summary["vector"]["overall"]["questions"] == 2


def test_unimplemented_strategy_rejected(tmp_path):
    ws = Workspace(tmp_path)
    ws.data_dir.mkdir(parents=True, exist_ok=True)
    ws.ensure_subdirs()
    with pytest.raises(ValueError, match="not implemented"):
        run_eval(
            ws,
            Config(),
            strategies=["lightrag"],
            questions_path=tmp_path / "q.jsonl",
            sample=None,
            store=None,
            emb=None,
            answer_llm=None,
            judge_llm=None,
        )


def test_refused_answerable_counts_as_wrong():
    records = [
        {
            "strategy": "vector",
            "type": "lookup",
            "answerable": True,
            "refused": True,
            "recall_at_5": 0.0,
            "mrr": 0.0,
            "correctness": 0.0,
            "faithfulness": None,
            "citation_accuracy": None,
            "seconds": 1.0,
            "tokens": 10,
            "judge_error": None,
        },
    ]
    block = summarize(records)["vector"]["overall"]
    assert block["false_refusal"] == 1.0
    assert block["correctness"] == 0.0


def test_fake_message_has_usage():
    assert FakeMessage("x").usage_metadata["total_tokens"] == 15
