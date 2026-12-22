from __future__ import annotations

import pytest

from filing_analyst.chunking import (
    MIN_CHUNK_CHARS,
    Chunk,
    chunk_filing,
    chunk_section,
)

PARA = "This is a paragraph of filing prose that says something specific. " * 4  # ~264 chars


def make_section(text: str, **overrides):
    kwargs = dict(
        text=text,
        item="1A",
        part="I",
        section_title="Risk Factors",
        company="Apple Inc.",
        cik=320193,
        form="10-K",
        accession="0000320193-25-000079",
        report_date="2025-09-27",
        index_url="https://example.test/index.htm",
    )
    kwargs.update(overrides)
    return chunk_section(**kwargs)


def test_short_section_becomes_one_chunk():
    chunks = make_section(PARA)
    assert len(chunks) == 1
    assert chunks[0].text.startswith("This is a paragraph")


def test_long_section_splits_into_several():
    chunks = make_section("\n\n".join([PARA] * 20), chunk_chars=600, overlap_chars=0)
    assert len(chunks) > 1
    assert all(len(chunk.text) <= 600 for chunk in chunks)


def test_paragraph_boundaries_are_respected():
    """A chunk must not begin or end mid-sentence when paragraphs fit."""
    chunks = make_section("\n\n".join([PARA] * 6), chunk_chars=600, overlap_chars=0)
    for chunk in chunks:
        assert chunk.text.startswith("This is a paragraph")
        assert chunk.text.rstrip().endswith("specific.")


def test_overlap_repeats_trailing_text():
    plain = "\n\n".join([f"Paragraph {i} says something distinct here." for i in range(12)])
    with_overlap = make_section(plain, chunk_chars=200, overlap_chars=60)
    without = make_section(plain, chunk_chars=200, overlap_chars=0)
    assert len(with_overlap) >= len(without)
    # Some text from the first chunk reappears in the second.
    assert any(
        line in with_overlap[1].text
        for line in with_overlap[0].text.split("\n\n")
    )


def test_overlap_is_inside_the_budget_not_added_on_top():
    """The budget exists to stay under the embedder's token limit.

    Carrying the overlap unconditionally let a chunk reach chunk_chars +
    overlap_chars, silently breaking the bound the docstring promises.
    """
    text = "\n\n".join([PARA] * 30)
    for chunk in make_section(text, chunk_chars=600, overlap_chars=200):
        assert len(chunk.text) <= 600, f"chunk of {len(chunk.text)} exceeds the budget"


def test_oversized_paragraph_splits_on_sentences():
    giant = "Sentence number one is here. " * 60  # one paragraph, no blank lines
    chunks = make_section(giant, chunk_chars=300, overlap_chars=0)
    assert len(chunks) > 1
    assert all(len(chunk.text) <= 300 for chunk in chunks)


def test_unpunctuated_giant_is_hard_cut():
    """A flattened table has no sentence boundaries to split on."""
    table = " | ".join(str(n) for n in range(2000))
    chunks = make_section(table, chunk_chars=400, overlap_chars=0)
    assert len(chunks) > 1
    assert all(len(chunk.text) <= 400 for chunk in chunks)


def test_tiny_fragments_are_dropped():
    chunks = make_section("None.")
    assert chunks == []
    assert len("None.") < MIN_CHUNK_CHARS


def test_empty_section_produces_nothing():
    assert make_section("") == []
    assert make_section("   \n\n  ") == []


def test_invalid_budgets_are_rejected():
    with pytest.raises(ValueError):
        make_section(PARA, chunk_chars=0)
    with pytest.raises(ValueError):
        make_section(PARA, chunk_chars=100, overlap_chars=100)


# --- provenance, which is what citations are made of -------------------------


def test_embed_text_carries_context_but_stored_text_does_not():
    """The vector gets provenance; the quotation must stay verbatim."""
    chunk = make_section(PARA)[0]
    assert "Apple Inc." in chunk.embed_text
    assert "Risk Factors" in chunk.embed_text
    assert chunk.text.startswith("This is a paragraph")
    assert "Apple Inc." not in chunk.text


def test_citation_is_human_readable():
    chunk = make_section(PARA)[0]
    assert chunk.citation == "Apple Inc. 10-K 2025-09-27, Item 1A"


def test_chunk_ids_are_unique_and_stable():
    chunks = make_section("\n\n".join([PARA] * 10), chunk_chars=400, overlap_chars=0)
    ids = [chunk.chunk_id for chunk in chunks]
    assert len(ids) == len(set(ids))
    again = make_section("\n\n".join([PARA] * 10), chunk_chars=400, overlap_chars=0)
    assert [c.chunk_id for c in again] == ids


def test_char_offsets_point_into_the_section():
    text = "\n\n".join([PARA] * 5)
    for chunk in make_section(text, chunk_chars=500, overlap_chars=0):
        assert 0 <= chunk.char_start < len(text)
        assert chunk.char_end > chunk.char_start


def test_undated_filing_falls_back_in_citation():
    chunk = make_section(PARA, report_date=None)[0]
    assert "undated" in chunk.embed_text
    assert "0000320193-25-000079" in chunk.citation


# --- whole-filing chunking ---------------------------------------------------


def filing_payload() -> dict:
    return {
        "company": "Apple Inc.",
        "cik": 320193,
        "form": "10-K",
        "accession": "0000320193-25-000079",
        "report_date": "2025-09-27",
        "index_url": "https://example.test/index.htm",
        "sections": [
            {"item": "1", "part": "I", "title": "Business", "text": PARA},
            {"item": "1A", "part": "I", "title": "Risk Factors", "text": PARA * 2},
            {"item": "6", "part": "II", "title": "Reserved", "text": "[Reserved]"},
        ],
    }


def test_chunk_filing_covers_every_substantial_section():
    chunks = chunk_filing(filing_payload())
    assert {chunk.item for chunk in chunks} == {"1", "1A"}, "Item 6 is too short to chunk"


def test_item_filter_is_applied():
    chunks = chunk_filing(filing_payload(), items=("1A",))
    assert {chunk.item for chunk in chunks} == {"1A"}


def test_chunk_index_is_global_across_sections():
    chunks = chunk_filing(filing_payload())
    assert [chunk.index for chunk in chunks] == list(range(len(chunks)))


def test_section_key_includes_part():
    chunk = chunk_filing(filing_payload(), items=("1A",))[0]
    assert chunk.section_key == "I.1A"
    assert isinstance(chunk, Chunk)
