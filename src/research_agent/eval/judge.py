"""LLM-as-judge: correctness against the reference, and per-sentence support."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass

from langchain_core.language_models import BaseChatModel
from pydantic import BaseModel, Field

from ..core.db import ChunkHit
from ..retrieval.evidence import CITATION_RE, format_evidence

JUDGE_PROMPT = """You grade an answer to a question about research papers.

You get the question, a reference answer written by a human, the numbered passages the \
answer was allowed to use, and the answer split into numbered sentences with their citations.

Return:
- correctness: 1 if the answer covers the reference answer's key facts with no wrong facts, \
0.5 if it is partly right or misses important facts, 0 if it is wrong or off-topic.
- sentences: one entry per answer sentence, in order, with
  - index: the sentence number
  - supported: true if any provided passage supports the sentence's claim
  - supporting_citations: which of the sentence's own cited passage numbers actually support \
it (empty if none do)

Judge support only from the passages, not from your own knowledge."""


class _SentenceVerdict(BaseModel):
    index: int
    supported: bool
    supporting_citations: list[int] = Field(default_factory=list)


class _Verdict(BaseModel):
    correctness: float
    sentences: list[_SentenceVerdict]


@dataclass
class SentenceJudgment:
    sentence: str
    cited: list[int]
    supported: bool
    supporting: list[int]


@dataclass
class Judgment:
    correctness: float
    sentences: list[SentenceJudgment]

    @property
    def faithfulness(self) -> float | None:
        if not self.sentences:
            return None
        return sum(s.supported for s in self.sentences) / len(self.sentences)

    @property
    def citation_accuracy(self) -> float | None:
        total = sum(len(s.cited) for s in self.sentences)
        if total == 0:
            return None
        return sum(len(s.supporting) for s in self.sentences) / total

    def to_dict(self) -> dict:
        return {
            **asdict(self),
            "faithfulness": self.faithfulness,
            "citation_accuracy": self.citation_accuracy,
        }


_SPLIT_RE = re.compile(r"(?<=[.!?\]])\s+|\n+")


def split_sentences(answer: str) -> list[tuple[str, list[int]]]:
    """Answer sentences with the passage numbers each one cites."""
    out = []
    for raw in _SPLIT_RE.split(answer):
        sentence = raw.strip(" *-\t")
        if len(sentence.split()) < 3:
            continue
        cited = []
        for m in CITATION_RE.finditer(sentence):
            for n in re.split(r"\s*,\s*", m.group(1)):
                if int(n) not in cited:
                    cited.append(int(n))
        out.append((sentence, cited))
    return out


def _snap_correctness(value: float) -> float:
    return min((0.0, 0.5, 1.0), key=lambda allowed: abs(allowed - value))


def judge_answer(
    llm: BaseChatModel, question: str, reference: str, answer: str, hits: list[ChunkHit]
) -> Judgment:
    sentences = split_sentences(answer)
    numbered = "\n".join(
        f"{i}: {s}  (cites: {cited or 'none'})" for i, (s, cited) in enumerate(sentences)
    )
    structured = llm.with_structured_output(_Verdict, method="json_schema")
    verdict: _Verdict = structured.invoke(
        [
            ("system", JUDGE_PROMPT),
            (
                "human",
                f"Question: {question}\n\nReference answer: {reference}\n\n"
                f"Passages:\n\n{format_evidence(hits)}\n\nAnswer sentences:\n{numbered}",
            ),
        ]
    )
    by_index = {v.index: v for v in verdict.sentences}
    judged = []
    for i, (sentence, cited) in enumerate(sentences):
        v = by_index.get(i)
        supported = bool(v and v.supported)
        # Only the sentence's own citations can count as supporting.
        supporting = sorted(set(v.supporting_citations) & set(cited)) if v else []
        judged.append(SentenceJudgment(sentence, cited, supported, supporting))
    return Judgment(_snap_correctness(verdict.correctness), judged)
