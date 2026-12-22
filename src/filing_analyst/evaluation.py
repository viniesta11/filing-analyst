"""The retrieval evaluation harness.

This runs with no API key and no model calls beyond the local embedder, which is
the point: retrieval quality is separable from generation quality, and it is the
half that actually decides whether a cited answer is possible. If the paragraph
holding the answer never reaches the context, no amount of prompting recovers
it — the model will instead produce something fluent and unsupported, which is
the failure this whole project exists to prevent.

Two levels of grading, because they fail differently:

**Section recall** asks whether any retrieved chunk came from the item that
holds the answer. Coarse, and generous — Item 1A is 68,000 characters, so
landing anywhere inside it is weak evidence.

**Phrase recall** asks whether a retrieved chunk actually contains a span of the
answer text. This is the honest number, and it is the one to quote. MRR and
precision are computed on this basis for the same reason.

Questions marked ``unanswerable`` are excluded from retrieval metrics and
counted separately: there is no right passage to find, so scoring retrieval
against them would reward and punish at random. They exist for the refusal
metrics in the generation stage.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from filing_analyst.generation import UsageLedger
from filing_analyst.pipeline import FABRICATED, Answer
from filing_analyst.retrieval import Retrieved, Retriever, Scope

_WS = re.compile(r"\s+")


def _normalise(text: str) -> str:
    """Collapse whitespace and case so a phrase survives chunk joining."""
    return _WS.sub(" ", text).strip().casefold()


@dataclass(frozen=True)
class GoldenQuestion:
    """One graded question."""

    id: str
    question: str
    items: tuple[str, ...] = ()
    must_contain: tuple[str, ...] = ()
    accession: str | None = None
    unanswerable: bool = False
    note: str = ""

    @classmethod
    def from_dict(cls, row: dict) -> GoldenQuestion:
        return cls(
            id=str(row["id"]),
            question=str(row["question"]),
            items=tuple(str(item).upper() for item in row.get("items", ())),
            must_contain=tuple(row.get("must_contain", ())),
            accession=row.get("accession"),
            unanswerable=bool(row.get("unanswerable", False)),
            note=str(row.get("note", "")),
        )


def load_golden(path: Path) -> list[GoldenQuestion]:
    """Read a golden set from JSONL, skipping blank lines."""
    rows = []
    for number, line in enumerate(
        Path(path).read_text(encoding="utf-8").splitlines(), start=1
    ):
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(GoldenQuestion.from_dict(json.loads(line)))
        except (ValueError, KeyError) as exc:
            raise ValueError(f"{path}:{number}: {exc}") from exc
    return rows


@dataclass
class QuestionResult:
    """What retrieval did for one question."""

    question: GoldenQuestion
    hits: list[Retrieved] = field(default_factory=list)
    section_hit_rank: int | None = None
    phrase_hit_rank: int | None = None
    phrase_hit_count: int = 0

    @property
    def found_section(self) -> bool:
        return self.section_hit_rank is not None

    @property
    def found_phrase(self) -> bool:
        return self.phrase_hit_rank is not None

    @property
    def reciprocal_rank(self) -> float:
        return 1.0 / self.phrase_hit_rank if self.phrase_hit_rank else 0.0


@dataclass
class EvaluationReport:
    """Aggregate retrieval metrics."""

    k: int
    graded: int
    skipped_unanswerable: int
    section_recall: float
    phrase_recall: float
    mean_reciprocal_rank: float
    precision_at_k: float
    results: list[QuestionResult] = field(default_factory=list)

    @property
    def misses(self) -> list[QuestionResult]:
        """Graded questions whose answer text was never retrieved."""
        return [r for r in self.results if not r.question.unanswerable and not r.found_phrase]

    def as_dict(self) -> dict:
        return {
            "k": self.k,
            "graded": self.graded,
            "skipped_unanswerable": self.skipped_unanswerable,
            "section_recall_at_k": round(self.section_recall, 4),
            "phrase_recall_at_k": round(self.phrase_recall, 4),
            "mrr": round(self.mean_reciprocal_rank, 4),
            "precision_at_k": round(self.precision_at_k, 4),
            "misses": [r.question.id for r in self.misses],
        }


def grade_question(question: GoldenQuestion, hits: Sequence[Retrieved]) -> QuestionResult:
    """Score one question's retrieved chunks."""
    result = QuestionResult(question=question, hits=list(hits))
    if question.unanswerable:
        return result

    phrases = [_normalise(phrase) for phrase in question.must_contain if phrase.strip()]
    wanted_items = set(question.items)

    for hit in hits:
        body = _normalise(hit.chunk.text)
        if (
            result.section_hit_rank is None
            and wanted_items
            and hit.chunk.item.upper() in wanted_items
        ):
            result.section_hit_rank = hit.rank
        if phrases and any(phrase in body for phrase in phrases):
            result.phrase_hit_count += 1
            if result.phrase_hit_rank is None:
                result.phrase_hit_rank = hit.rank

    return result


def evaluate(
    retriever: Retriever,
    questions: Iterable[GoldenQuestion],
    *,
    k: int = 10,
    scope_to_accession: bool = True,
) -> EvaluationReport:
    """Run the golden set through a retriever and aggregate the metrics.

    Args:
        retriever: The retriever under test.
        questions: The golden set.
        k: Depth to retrieve and grade at.
        scope_to_accession: Restrict each question to the filing it was written
            against. True by default because a corpus spanning several years
            contains near-identical passages, and an unscoped hit on the wrong
            year would be scored as a success while being the wrong answer.
    """
    results: list[QuestionResult] = []
    graded = 0
    skipped = 0

    for question in questions:
        scope = (
            Scope(accessions=frozenset({question.accession}))
            if scope_to_accession and question.accession
            else None
        )
        hits = retriever.search(question.question, k=k, scope=scope)
        result = grade_question(question, hits)
        results.append(result)
        if question.unanswerable:
            skipped += 1
        else:
            graded += 1

    scored = [r for r in results if not r.question.unanswerable]
    if not scored:
        return EvaluationReport(k, 0, skipped, 0.0, 0.0, 0.0, 0.0, results)

    return EvaluationReport(
        k=k,
        graded=graded,
        skipped_unanswerable=skipped,
        section_recall=sum(r.found_section for r in scored) / len(scored),
        phrase_recall=sum(r.found_phrase for r in scored) / len(scored),
        mean_reciprocal_rank=sum(r.reciprocal_rank for r in scored) / len(scored),
        precision_at_k=sum(r.phrase_hit_count for r in scored) / (len(scored) * k),
        results=results,
    )


def validate_golden(questions: Iterable[GoldenQuestion], corpus_text: str) -> list[str]:
    """Check that every expected phrase actually occurs in the corpus.

    A golden set is only a measurement if its answers are really in the
    documents. A typo in an expected phrase shows up as a retrieval failure and
    sends you debugging the retriever, so this is checked before the harness
    is believed rather than after.

    Returns:
        Human-readable problems. Empty means the set is self-consistent.
    """
    haystack = _normalise(corpus_text)
    problems: list[str] = []
    for question in questions:
        if question.unanswerable:
            if question.must_contain or question.items:
                problems.append(
                    f"{question.id}: marked unanswerable but names expected content"
                )
            continue
        if not question.must_contain:
            problems.append(f"{question.id}: answerable but has no must_contain phrase")
        for phrase in question.must_contain:
            if _normalise(phrase) not in haystack:
                problems.append(f"{question.id}: phrase not found in corpus: {phrase!r}")
    return problems


# ---------------------------------------------------------------------------
# Generation metrics
# ---------------------------------------------------------------------------
#
# Deliberately cheap to compute. The golden set already carries the span the
# answer must contain, so "did it actually answer correctly" is a substring test
# against the final text -- no LLM judge, no judge-of-the-judge, no spend, and
# no disagreement between runs. An LLM judge would be needed for nuanced partial
# credit; it is not needed to catch the failures that matter here.
#
# Fabricated citations are likewise counted mechanically: a claim citing an
# excerpt that was never retrieved is caught by set membership.


@dataclass
class AnswerResult:
    """What the pipeline did with one golden question."""

    question: GoldenQuestion
    answer: "Answer"

    @property
    def grounded(self) -> bool:
        """The shown answer contains an expected span."""
        if self.question.unanswerable or not self.question.must_contain:
            return False
        body = _normalise(self.answer.text)
        return any(_normalise(phrase) in body for phrase in self.question.must_contain)

    @property
    def correctly_refused(self) -> bool:
        return self.question.unanswerable and self.answer.refused

    @property
    def wrongly_refused(self) -> bool:
        return not self.question.unanswerable and self.answer.refused

    @property
    def wrongly_answered(self) -> bool:
        """Produced an answer to something the filings cannot support."""
        return self.question.unanswerable and not self.answer.refused


@dataclass
class AnswerReport:
    """Aggregate generation metrics."""

    answerable: int
    unanswerable: int
    grounded_rate: float
    false_refusal_rate: float
    correct_refusal_rate: float
    claims_total: int
    claims_dropped: int
    fabricated_citations: int
    input_tokens: int
    output_tokens: int
    total_cost: float | None
    results: list[AnswerResult] = field(default_factory=list)

    @property
    def claim_drop_rate(self) -> float:
        """Share of drafted claims the verifier cut.

        Not a quality score on its own: zero could mean a careful answerer or a
        rubber-stamp verifier, and the two are told apart by the grounded and
        refusal rates beside it.
        """
        return self.claims_dropped / self.claims_total if self.claims_total else 0.0

    def as_dict(self) -> dict:
        return {
            "answerable": self.answerable,
            "unanswerable": self.unanswerable,
            "grounded_rate": round(self.grounded_rate, 4),
            "false_refusal_rate": round(self.false_refusal_rate, 4),
            "correct_refusal_rate": round(self.correct_refusal_rate, 4),
            "claims_total": self.claims_total,
            "claims_dropped": self.claims_dropped,
            "claim_drop_rate": round(self.claim_drop_rate, 4),
            "fabricated_citations": self.fabricated_citations,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_cost": self.total_cost,
        }


def evaluate_answers(
    pipeline,
    questions: Iterable[GoldenQuestion],
    *,
    k: int = 8,
    scope_to_accession: bool = True,
    prices: dict[str, tuple[float, float]] | None = None,
) -> AnswerReport:
    """Run the golden set through an answer pipeline and aggregate the metrics.

    Args:
        pipeline: An object with ``answer(question, *, scope, k)``.
        questions: The golden set, answerable and unanswerable alike.
        k: Excerpts to retrieve per question.
        scope_to_accession: Restrict each question to its own filing.
        prices: Optional ``{model: (input_per_million, output_per_million)}``.
    """
    results: list[AnswerResult] = []
    input_tokens = output_tokens = 0
    all_calls = []

    for question in questions:
        scope = (
            Scope(accessions=frozenset({question.accession}))
            if scope_to_accession and question.accession
            else None
        )
        answer = pipeline.answer(question.question, scope=scope, k=k)
        results.append(AnswerResult(question=question, answer=answer))
        input_tokens += answer.usage.input_tokens
        output_tokens += answer.usage.output_tokens
        all_calls.extend(answer.usage.calls)

    answerable = [r for r in results if not r.question.unanswerable]
    unanswerable = [r for r in results if r.question.unanswerable]
    claims = [claim for r in results for claim in r.answer.claims]

    combined = UsageLedger(calls=all_calls)
    return AnswerReport(
        answerable=len(answerable),
        unanswerable=len(unanswerable),
        grounded_rate=(
            sum(r.grounded for r in answerable) / len(answerable) if answerable else 0.0
        ),
        false_refusal_rate=(
            sum(r.wrongly_refused for r in answerable) / len(answerable)
            if answerable
            else 0.0
        ),
        correct_refusal_rate=(
            sum(r.correctly_refused for r in unanswerable) / len(unanswerable)
            if unanswerable
            else 0.0
        ),
        claims_total=len(claims),
        claims_dropped=sum(1 for claim in claims if not claim.is_supported),
        fabricated_citations=sum(
            1 for claim in claims if claim.verdict == FABRICATED
        ),
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_cost=combined.total_cost(prices),
        results=results,
    )
