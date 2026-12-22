"""The retrieval regression gate.

These tests exist because a gate is only worth having if it fails for the right
reason. A gate that cannot fail proves nothing; one that fails on noise gets
switched off within a week; and one that compares scores across two different
corpora reports a quality regression when all that changed was the filings
indexed.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from filing_analyst.chunking import Chunk
from filing_analyst.cli import main
from filing_analyst.embeddings import HashingEmbedder
from filing_analyst.store import NumpyStore


def make_chunk(chunk_id: str, text: str, **overrides) -> Chunk:
    kwargs = dict(
        chunk_id=chunk_id,
        text=text,
        company="Apple Inc.",
        cik=320193,
        form="10-K",
        accession="0000320193-25-000079",
        report_date="2025-09-27",
        item="1",
        part="I",
        section_title="Business",
        index=0,
        char_start=0,
        char_end=len(text),
    )
    kwargs.update(overrides)
    return Chunk(**kwargs)


CORPUS = [
    make_chunk("a", "iphone runs the ios operating system built by apple"),
    make_chunk("b", "the fiscal year ends on the last saturday of september"),
    make_chunk("c", "mac computers run the macos operating system"),
    make_chunk("d", "manufacturing is concentrated in asia", item="1A"),
    make_chunk("e", "the company depends on carrier partners for distribution"),
    make_chunk("f", "research and development expense rose year over year", item="7"),
]

# Six questions, so one question is 16.7 points rather than 50. A golden set
# this small makes the gate's tolerance arithmetic visible: see
# test_tolerance_is_measured_in_questions_not_percent.
GOLDEN = [
    {
        "id": "q1",
        "question": "what operating system do iphones run",
        "accession": "0000320193-25-000079",
        "items": ["1"],
        "must_contain": ["ios operating system"],
    },
    {
        "id": "q2",
        "question": "when does the fiscal year end",
        "accession": "0000320193-25-000079",
        "items": ["1"],
        "must_contain": ["last saturday of september"],
    },
    {
        "id": "q3",
        "question": "what operating system do mac computers run",
        "accession": "0000320193-25-000079",
        "items": ["1"],
        "must_contain": ["macos operating system"],
    },
    {
        "id": "q4",
        "question": "where is manufacturing concentrated",
        "accession": "0000320193-25-000079",
        "items": ["1A"],
        "must_contain": ["concentrated in asia"],
    },
    {
        "id": "q5",
        "question": "who does the company depend on for distribution",
        "accession": "0000320193-25-000079",
        "items": ["1"],
        "must_contain": ["carrier partners"],
    },
    {
        "id": "q6",
        "question": "what happened to research and development expense",
        "accession": "0000320193-25-000079",
        "items": ["7"],
        "must_contain": ["research and development expense rose"],
    },
]


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    """An indexed corpus and a golden set written against it."""
    embedder = HashingEmbedder(dimension=64)
    store = NumpyStore(embedder.dimension, embedder_name=embedder.name)
    vectors = embedder.encode([chunk.text for chunk in CORPUS])
    store.add(CORPUS, vectors)
    index_dir = tmp_path / "index"
    store.save(index_dir)

    golden = tmp_path / "golden.jsonl"
    golden.write_text(
        "\n".join(json.dumps(row) for row in GOLDEN) + "\n", encoding="utf-8"
    )
    return tmp_path


def run_gate(workspace: Path, *extra: str) -> int:
    return main(
        [
            "gate",
            "--index",
            str(workspace / "index"),
            "--golden",
            str(workspace / "golden.jsonl"),
            "--thresholds",
            str(workspace / "thresholds.json"),
            "--retriever",
            "lexical",
            *extra,
        ]
    )


def test_record_creates_the_file_it_exists_to_create(workspace: Path) -> None:
    thresholds = workspace / "thresholds.json"
    assert not thresholds.exists()

    assert run_gate(workspace, "--record") == 0

    payload = json.loads(thresholds.read_text(encoding="utf-8"))
    assert payload["metrics"]["phrase_recall_at_10"] == pytest.approx(1.0)
    assert payload["corpus"]["chunks"] == len(CORPUS)
    assert payload["graded_questions"] == len(GOLDEN)


def test_checking_without_a_baseline_fails_rather_than_passing_vacuously(
    workspace: Path,
) -> None:
    assert run_gate(workspace) == 1


def test_a_recorded_baseline_reproduces(workspace: Path) -> None:
    assert run_gate(workspace, "--record") == 0
    assert run_gate(workspace) == 0


def test_the_gate_fails_when_quality_actually_drops(workspace: Path) -> None:
    """Anti-vacuity: raise the bar past what the retriever can reach."""
    assert run_gate(workspace, "--record") == 0

    thresholds = workspace / "thresholds.json"
    payload = json.loads(thresholds.read_text(encoding="utf-8"))
    one_question = 1.0 / payload["graded_questions"]
    before = payload["metrics"]["mrr_at_10"]
    planted = before + 2 * one_question
    payload["metrics"]["mrr_at_10"] = planted
    thresholds.write_text(json.dumps(payload), encoding="utf-8")

    # The planted regression has to exceed the tolerance, or this test would
    # pass with the gate doing nothing at all.
    assert planted - before > one_question, "planted drop is inside the tolerance"
    assert run_gate(workspace) == 1


def test_tolerance_is_measured_in_questions_not_percent(workspace: Path) -> None:
    """One question of movement is the finest step the metric can take.

    With a two-question golden set a single flip is 50 points. A percentage
    tolerance tight enough to catch a real regression on a large golden set
    would fail here on a change the harness cannot even represent, so the
    tolerance is denominated in questions.
    """
    assert run_gate(workspace, "--record") == 0

    thresholds = workspace / "thresholds.json"
    payload = json.loads(thresholds.read_text(encoding="utf-8"))
    recorded = payload["metrics"]["phrase_recall_at_10"]
    one_question = 1.0 / payload["graded_questions"]

    # Exactly one question worse: tolerated by default.
    payload["metrics"]["phrase_recall_at_10"] = recorded + one_question
    thresholds.write_text(json.dumps(payload), encoding="utf-8")
    assert run_gate(workspace) == 0

    # The same drop is caught once the gate is told to tolerate nothing.
    assert run_gate(workspace, "--slack-questions", "0") == 1


def test_a_baseline_from_a_different_corpus_is_refused_not_compared(
    workspace: Path,
) -> None:
    """A red build with the wrong explanation is worse than no gate."""
    assert run_gate(workspace, "--record") == 0

    thresholds = workspace / "thresholds.json"
    payload = json.loads(thresholds.read_text(encoding="utf-8"))
    payload["corpus"]["chunks"] = payload["corpus"]["chunks"] + 500
    thresholds.write_text(json.dumps(payload), encoding="utf-8")

    assert run_gate(workspace) == 1


def test_a_different_filing_set_is_also_refused(workspace: Path) -> None:
    assert run_gate(workspace, "--record") == 0

    thresholds = workspace / "thresholds.json"
    payload = json.loads(thresholds.read_text(encoding="utf-8"))
    payload["corpus"]["accessions"] = ["0000320193-24-000123"]
    thresholds.write_text(json.dumps(payload), encoding="utf-8")

    assert run_gate(workspace) == 1


def test_a_missing_index_degrades_instead_of_crashing(tmp_path: Path) -> None:
    assert (
        main(
            [
                "gate",
                "--index",
                str(tmp_path / "nope"),
                "--golden",
                str(tmp_path / "golden.jsonl"),
            ]
        )
        == 1
    )


def test_a_missing_golden_set_is_reported(workspace: Path) -> None:
    assert (
        main(
            [
                "gate",
                "--index",
                str(workspace / "index"),
                "--golden",
                str(workspace / "absent.jsonl"),
            ]
        )
        == 1
    )
