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

from filing_analyst.retrieval import DenseRetriever, Retrieved, Scope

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
    retriever: DenseRetriever,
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
