from __future__ import annotations

import json

import pytest

from filing_analyst.chunking import Chunk
from filing_analyst.embeddings import HashingEmbedder
from filing_analyst.evaluation import (
    GoldenQuestion,
    evaluate,
    grade_question,
    load_golden,
    validate_golden,
)
from filing_analyst.retrieval import DenseRetriever, Retrieved
from filing_analyst.store import NumpyStore


def make_chunk(text: str, item: str = "1A", chunk_id: str = "x") -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        text=text,
        company="Apple Inc.",
        cik=320193,
        form="10-K",
        accession="0000320193-25-000079",
        report_date="2025-09-27",
        item=item,
        part="I",
        section_title="Risk Factors",
        index=0,
        char_start=0,
        char_end=len(text),
    )


def hit(text: str, rank: int, item: str = "1A") -> Retrieved:
    return Retrieved(chunk=make_chunk(text, item=item, chunk_id=f"c{rank}"), score=1.0, rank=rank)


QUESTION = GoldenQuestion(
    id="q1",
    question="Where are supplier facilities located?",
    items=("1A",),
    must_contain=("located outside the U.S.",),
    accession="0000320193-25-000079",
)


# --- grading -------------------------------------------------------------------


def test_phrase_hit_is_recorded_with_its_rank():
    result = grade_question(
        QUESTION,
        [hit("unrelated text", 1), hit("facilities are located outside the U.S. today", 2)],
    )
    assert result.found_phrase
    assert result.phrase_hit_rank == 2
    assert result.reciprocal_rank == pytest.approx(0.5)


def test_phrase_matching_ignores_case_and_whitespace():
    """Chunks join paragraphs with newlines, so a phrase can span whitespace."""
    result = grade_question(QUESTION, [hit("LOCATED\n\nOUTSIDE   the u.s.", 1)])
    assert result.found_phrase


def test_section_hit_is_separate_from_phrase_hit():
    """Landing in the right 68k-character section is not the same as finding the answer."""
    result = grade_question(QUESTION, [hit("some other risk entirely", 1, item="1A")])
    assert result.found_section
    assert not result.found_phrase
    assert result.reciprocal_rank == 0.0


def test_wrong_section_scores_nothing():
    result = grade_question(QUESTION, [hit("some other risk entirely", 1, item="7")])
    assert not result.found_section
    assert not result.found_phrase


def test_multiple_phrase_hits_are_counted_for_precision():
    result = grade_question(
        QUESTION,
        [hit("located outside the U.S.", 1), hit("also located outside the U.S.", 2)],
    )
    assert result.phrase_hit_count == 2
    assert result.phrase_hit_rank == 1


def test_unanswerable_questions_are_not_graded():
    unanswerable = GoldenQuestion(id="q9", question="Future dividend?", unanswerable=True)
    result = grade_question(unanswerable, [hit("anything at all", 1)])
    assert not result.found_phrase
    assert not result.found_section


# --- golden set loading and validation -------------------------------------------


def test_load_golden_skips_blank_lines(tmp_path):
    path = tmp_path / "g.jsonl"
    path.write_text(
        json.dumps({"id": "a", "question": "q?", "items": ["1a"], "must_contain": ["x"]})
        + "\n\n",
        encoding="utf-8",
    )
    loaded = load_golden(path)
    assert len(loaded) == 1
    assert loaded[0].items == ("1A",), "items are upper-cased on load"


def test_load_golden_reports_the_offending_line(tmp_path):
    path = tmp_path / "g.jsonl"
    path.write_text('{"question": "no id"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="g.jsonl:1"):
        load_golden(path)


def test_validate_catches_a_phrase_absent_from_the_corpus():
    """A typo in the golden set must not read as a retrieval failure."""
    problems = validate_golden([QUESTION], "the corpus says nothing of the kind")
    assert len(problems) == 1
    assert "phrase not found" in problems[0]


def test_validate_passes_when_the_phrase_is_present():
    assert validate_golden([QUESTION], "facilities are located outside the U.S.") == []


def test_validate_catches_an_answerable_question_with_no_phrase():
    bare = GoldenQuestion(id="q2", question="What?", items=("1A",))
    problems = validate_golden([bare], "anything")
    assert any("no must_contain" in problem for problem in problems)


def test_validate_catches_a_contradictory_unanswerable():
    contradictory = GoldenQuestion(
        id="q3", question="What?", unanswerable=True, must_contain=("something",)
    )
    problems = validate_golden([contradictory], "something")
    assert any("marked unanswerable" in problem for problem in problems)


# --- end to end over a tiny corpus -------------------------------------------------


def test_evaluate_aggregates_over_a_real_retriever():
    embedder = HashingEmbedder(64)
    chunks = [
        make_chunk("supplier facilities are located outside the U.S.", "1A", "a"),
        make_chunk("revenue increased on iphone net sales", "7", "b"),
    ]
    store = NumpyStore(embedder.dimension, embedder_name=embedder.name)
    store.add(chunks, embedder.encode([c.embed_text for c in chunks]))

    questions = [
        QUESTION,
        GoldenQuestion(id="q9", question="Future dividend?", unanswerable=True),
    ]
    report = evaluate(DenseRetriever(store, embedder), questions, k=2)

    assert report.graded == 1
    assert report.skipped_unanswerable == 1
    assert report.phrase_recall == 1.0
    assert report.misses == []
    assert report.as_dict()["phrase_recall_at_k"] == 1.0


def test_evaluate_with_only_unanswerable_questions_does_not_divide_by_zero():
    embedder = HashingEmbedder(64)
    store = NumpyStore(embedder.dimension)
    report = evaluate(
        DenseRetriever(store, embedder),
        [GoldenQuestion(id="q9", question="?", unanswerable=True)],
        k=5,
    )
    assert report.graded == 0
    assert report.phrase_recall == 0.0


def test_scoping_to_accession_keeps_years_apart():
    """Filings repeat language across years; an unscoped hit can be the wrong year."""
    embedder = HashingEmbedder(64)
    this_year = make_chunk("located outside the U.S.", "1A", "new")
    last_year = Chunk(
        chunk_id="old",
        text="located outside the U.S.",
        company="Apple Inc.",
        cik=320193,
        form="10-K",
        accession="0000320193-24-000123",
        report_date="2024-09-28",
        item="1A",
        part="I",
        section_title="Risk Factors",
        index=1,
        char_start=0,
        char_end=24,
    )
    store = NumpyStore(embedder.dimension)
    store.add([this_year, last_year], embedder.encode([c.embed_text for c in [this_year, last_year]]))

    report = evaluate(DenseRetriever(store, embedder), [QUESTION], k=5)
    hits = report.results[0].hits
    assert {h.chunk.accession for h in hits} == {"0000320193-25-000079"}
