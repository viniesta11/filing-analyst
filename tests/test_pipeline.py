from __future__ import annotations

import json

import pytest

from filing_analyst.chunking import Chunk
from filing_analyst.evaluation import GoldenQuestion, evaluate_answers
from filing_analyst.generation import (
    ParseError,
    ScriptedClient,
    Usage,
    UsageLedger,
    load_price_table,
    parse_json_object,
)
from filing_analyst.pipeline import (
    FABRICATED,
    SUPPORTED,
    UNCITED,
    UNSUPPORTED,
    Answerer,
    AnswerPipeline,
    Verifier,
    format_excerpts,
)
from filing_analyst.retrieval import Retrieved


def make_chunk(chunk_id: str, text: str, item: str = "1A") -> Chunk:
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


SUPPLY = make_chunk(
    "supply", "A majority of the Company supplier facilities are located outside the U.S."
)
SALES = make_chunk("sales", "Total net sales were 416,161 in 2025.", item="7")


class StubRetriever:
    def __init__(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks

    def search(self, question, *, k=10, scope=None):
        return [
            Retrieved(chunk=chunk, score=1.0 - i / 10, rank=i + 1)
            for i, chunk in enumerate(self.chunks[:k])
        ]


def answered(claims: list[dict]) -> str:
    return json.dumps({"refused": False, "reason": "", "claims": claims})


def verdict(value: str, reason: str = "") -> str:
    return json.dumps({"verdict": value, "reason": reason})


def build(responses: list[str], chunks: list[Chunk] | None = None, k: int = 2):
    client = ScriptedClient(responses)
    return (
        AnswerPipeline(
            StubRetriever(chunks if chunks is not None else [SUPPLY, SALES]),
            Answerer(client, "test-model"),
            Verifier(client, "test-model"),
            k=k,
        ),
        client,
    )


# --- JSON parsing ---------------------------------------------------------------


def test_parses_bare_json():
    assert parse_json_object('{"a": 1}') == {"a": 1}


def test_parses_json_wrapped_in_prose_and_fences():
    assert parse_json_object('Here you go:\n```json\n{"a": 1}\n```\nhope that helps')["a"] == 1


def test_parse_failure_raises_rather_than_guessing():
    with pytest.raises(ParseError):
        parse_json_object("I think the answer is probably yes.")
    with pytest.raises(ParseError):
        parse_json_object("")
    with pytest.raises(ParseError, match="malformed"):
        parse_json_object('{"a": }')


def test_a_json_array_is_rejected():
    """Valid JSON, wrong shape. There is no object to extract from it."""
    with pytest.raises(ParseError, match="no JSON object found"):
        parse_json_object("[1, 2, 3]")


def test_an_object_nested_in_an_array_is_recovered():
    assert parse_json_object('[{"verdict": "supported"}]') == {"verdict": "supported"}


# --- usage and pricing -------------------------------------------------------------


def test_unpriced_usage_reports_no_cost():
    """A stale rate committed to a repo looks authoritative. None is honest."""
    assert Usage("m", 1000, 500).cost(None) is None
    assert Usage("m", 1000, 500).cost({"other": (1.0, 1.0)}) is None


def test_priced_usage_converts_per_million():
    assert Usage("m", 1_000_000, 1_000_000).cost({"m": (3.0, 15.0)}) == pytest.approx(18.0)


def test_a_partially_priced_ledger_reports_no_total():
    """A total that silently omits the costliest model is worse than no total."""
    ledger = UsageLedger([Usage("priced", 10, 10), Usage("unpriced", 10, 10)])
    assert ledger.total_cost({"priced": (1.0, 1.0)}) is None


def test_price_table_parsing():
    table = load_price_table("claude-sonnet-5-5=3:15, claude-haiku-5-5=0.8:4")
    assert table["claude-sonnet-5-5"] == (3.0, 15.0)
    assert table["claude-haiku-5-5"] == (0.8, 4.0)


def test_unparseable_price_entries_are_skipped_not_fatal():
    assert load_price_table("good=1:2,garbage,also=bad") == {"good": (1.0, 2.0)}


# --- excerpt labelling -------------------------------------------------------------


def test_excerpts_are_labelled_e1_upwards():
    """Models copy short labels accurately and mangle accession-shaped ids."""
    text, mapping = format_excerpts(StubRetriever([SUPPLY, SALES]).search("q"))
    assert "[E1]" in text and "[E2]" in text
    assert mapping["E1"].chunk_id == "supply"


# --- the pipeline ---------------------------------------------------------------------


def test_verified_claim_reaches_the_answer_with_its_citation():
    pipeline, _ = build(
        [
            answered([{"text": "Supplier facilities are outside the U.S.", "cites": ["E1"]}]),
            verdict(SUPPORTED, "the excerpt states it"),
        ]
    )
    answer = pipeline.answer("Where are supplier facilities?")
    assert not answer.refused
    assert answer.text == "Supplier facilities are outside the U.S."
    assert answer.citations == ["Apple Inc. 10-K 2025-09-27, Item 1A"]


def test_unsupported_claim_is_cut_before_the_user_sees_it():
    pipeline, _ = build(
        [
            answered([{"text": "Apple will raise its dividend next year.", "cites": ["E1"]}]),
            verdict(UNSUPPORTED, "the excerpt says nothing about dividends"),
        ]
    )
    answer = pipeline.answer("Will the dividend rise?")
    assert answer.refused, "nothing survived, so there is no answer to show"
    assert "dividend" not in answer.text
    assert answer.dropped_claims[0].verdict == UNSUPPORTED


def test_mixed_claims_keep_only_the_supported_one():
    pipeline, _ = build(
        [
            answered(
                [
                    {"text": "Facilities are outside the U.S.", "cites": ["E1"]},
                    {"text": "This caused a 12% margin decline.", "cites": ["E1"]},
                ]
            ),
            verdict(SUPPORTED),
            verdict(UNSUPPORTED, "no margin figure in the excerpt"),
        ]
    )
    answer = pipeline.answer("q")
    assert answer.text == "Facilities are outside the U.S."
    assert len(answer.supported_claims) == 1
    assert len(answer.dropped_claims) == 1


def test_the_verifier_only_sees_the_cited_excerpt():
    """The decision the whole design rests on.

    If the verifier saw every retrieved excerpt it could confirm a claim against
    a different one, and the citation would become decorative: right answer,
    wrong pointer, undetectable by the reader.
    """
    pipeline, client = build(
        [answered([{"text": "Net sales were 416,161.", "cites": ["E2"]}]), verdict(SUPPORTED)]
    )
    pipeline.answer("What were net sales?")

    _, verifier_prompt = client.prompts[1]
    assert "416,161" in verifier_prompt
    assert "supplier facilities" not in verifier_prompt.lower()


def test_fabricated_citation_is_caught_without_a_model_call():
    """E9 was never offered. A set membership test settles it."""
    pipeline, client = build(
        [answered([{"text": "Something confident.", "cites": ["E9"]}])]
    )
    answer = pipeline.answer("q")
    assert answer.refused
    assert answer.fabricated_citations[0].verdict == FABRICATED
    assert len(client.prompts) == 1, "no verifier call was spent on it"


def test_claim_with_no_citation_is_rejected():
    pipeline, _ = build([answered([{"text": "An uncited assertion.", "cites": []}])])
    answer = pipeline.answer("q")
    assert answer.refused
    assert answer.dropped_claims[0].verdict == UNCITED


def test_explicit_refusal_is_passed_through():
    pipeline, _ = build(
        [json.dumps({"refused": True, "reason": "the excerpts do not cover 2028", "claims": []})]
    )
    answer = pipeline.answer("What will the 2028 dividend be?")
    assert answer.refused
    assert "2028" in answer.refusal_reason


def test_empty_retrieval_refuses_without_calling_the_model():
    pipeline, client = build([], chunks=[])
    answer = pipeline.answer("q")
    assert answer.refused
    assert "nothing in the indexed filings matched" in answer.refusal_reason
    assert client.prompts == []


def test_unparseable_answerer_response_fails_closed():
    pipeline, _ = build(["I'm fairly sure the answer is yes."])
    answer = pipeline.answer("q")
    assert answer.refused
    assert "unusable response" in answer.refusal_reason


def test_unparseable_verifier_response_fails_closed():
    """An unreadable verdict is not a passing verdict."""
    pipeline, _ = build(
        [answered([{"text": "A claim.", "cites": ["E1"]}]), "looks fine to me"]
    )
    answer = pipeline.answer("q")
    assert answer.refused
    assert answer.dropped_claims[0].verdict == UNSUPPORTED


def test_an_unknown_verdict_string_is_treated_as_unsupported():
    pipeline, _ = build(
        [answered([{"text": "A claim.", "cites": ["E1"]}]), verdict("probably")]
    )
    assert pipeline.answer("q").refused


def test_empty_claim_list_refuses():
    pipeline, _ = build([answered([])])
    answer = pipeline.answer("q")
    assert answer.refused
    assert "no claims" in answer.refusal_reason


def test_malformed_claim_entries_are_skipped():
    pipeline, _ = build(
        [
            answered([{"text": "", "cites": ["E1"]}]),  # blank text only
        ]
    )
    assert pipeline.answer("q").refused


def test_usage_is_recorded_across_both_stages():
    pipeline, _ = build(
        [answered([{"text": "A claim.", "cites": ["E1"]}]), verdict(SUPPORTED)]
    )
    answer = pipeline.answer("q")
    assert len(answer.usage.calls) == 2
    assert answer.usage.input_tokens > 0


def test_one_verifier_call_per_claim():
    pipeline, client = build(
        [
            answered(
                [
                    {"text": "One.", "cites": ["E1"]},
                    {"text": "Two.", "cites": ["E2"]},
                    {"text": "Three.", "cites": ["E1"]},
                ]
            ),
            verdict(SUPPORTED),
            verdict(SUPPORTED),
            verdict(SUPPORTED),
        ]
    )
    pipeline.answer("q")
    assert len(client.prompts) == 4, "one draft plus one check per claim"


# --- generation metrics ------------------------------------------------------------


def test_grounded_rate_needs_no_llm_judge():
    """The golden set already holds the span, so correctness is a substring test."""
    pipeline, _ = build(
        [
            answered(
                [{"text": "They are located outside the U.S. mostly.", "cites": ["E1"]}]
            ),
            verdict(SUPPORTED),
        ]
    )
    question = GoldenQuestion(
        id="q1",
        question="Where are supplier facilities?",
        items=("1A",),
        must_contain=("located outside the U.S.",),
    )
    report = evaluate_answers(pipeline, [question], k=2)
    assert report.grounded_rate == 1.0
    assert report.false_refusal_rate == 0.0


def test_refusing_the_unanswerable_scores_correctly():
    pipeline, _ = build(
        [json.dumps({"refused": True, "reason": "not disclosed", "claims": []})]
    )
    question = GoldenQuestion(id="u1", question="2028 dividend?", unanswerable=True)
    report = evaluate_answers(pipeline, [question], k=2)
    assert report.correct_refusal_rate == 1.0
    assert report.results[0].correctly_refused


def test_answering_the_unanswerable_is_surfaced():
    """The failure that matters most: a confident answer with nothing behind it."""
    pipeline, _ = build(
        [answered([{"text": "The dividend will be $1.20.", "cites": ["E1"]}]), verdict(SUPPORTED)]
    )
    question = GoldenQuestion(id="u1", question="2028 dividend?", unanswerable=True)
    report = evaluate_answers(pipeline, [question], k=2)
    assert report.correct_refusal_rate == 0.0
    assert report.results[0].wrongly_answered


def test_false_refusal_is_counted_against_answerable_questions():
    pipeline, _ = build([json.dumps({"refused": True, "reason": "unsure", "claims": []})])
    question = GoldenQuestion(
        id="q1", question="Where?", items=("1A",), must_contain=("outside the U.S.",)
    )
    report = evaluate_answers(pipeline, [question], k=2)
    assert report.false_refusal_rate == 1.0
    assert report.grounded_rate == 0.0


def test_report_counts_dropped_claims_and_fabrications():
    pipeline, _ = build(
        [answered([{"text": "Invented.", "cites": ["E7"]}])]
    )
    question = GoldenQuestion(
        id="q1", question="Where?", items=("1A",), must_contain=("outside the U.S.",)
    )
    report = evaluate_answers(pipeline, [question], k=2)
    assert report.claims_total == 1
    assert report.claims_dropped == 1
    assert report.fabricated_citations == 1
    assert report.claim_drop_rate == 1.0
    assert report.as_dict()["fabricated_citations"] == 1


def test_report_with_no_claims_does_not_divide_by_zero():
    pipeline, _ = build([json.dumps({"refused": True, "reason": "x", "claims": []})])
    question = GoldenQuestion(id="u1", question="?", unanswerable=True)
    report = evaluate_answers(pipeline, [question], k=2)
    assert report.claim_drop_rate == 0.0
    assert report.grounded_rate == 0.0
