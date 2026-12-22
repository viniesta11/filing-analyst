from __future__ import annotations

import pytest

from filing_analyst.chunking import Chunk
from filing_analyst.lexical import BM25Index, tokenise
from filing_analyst.retrieval import (
    HybridRetriever,
    LexicalRetriever,
    Retrieved,
    Scope,
)


def make_chunk(chunk_id: str, text: str, item: str = "1A", **overrides) -> Chunk:
    kwargs = dict(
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
    kwargs.update(overrides)
    return Chunk(**kwargs)


CORPUS = [
    make_chunk(
        "supply",
        "The Company global supply chain is large and complex and a majority of the "
        "Company supplier facilities, including manufacturing and assembly sites, "
        "are located outside the U.S.",
        item="1A",
    ),
    make_chunk(
        "outsourcing",
        "The Company depends on component and product manufacturing and logistical "
        "services provided by outsourcing partners.",
        item="1A",
    ),
    make_chunk(
        "sales",
        "Total net sales were 416,161 in 2025 compared with 391,035 in 2024.",
        item="7",
    ),
    make_chunk("liquidity", "Cash and marketable securities totaled 132.4 billion.", item="7"),
]


# --- tokenisation -------------------------------------------------------------


def test_numbers_with_separators_survive_tokenisation():
    """Splitting 416,161 into 416 and 161 destroys the match and the term stats."""
    assert "416,161" in tokenise("Total net sales were 416,161 in 2025")
    assert "132.4" in tokenise("totaled 132.4 billion")


def test_tokenisation_is_case_folded():
    assert tokenise("Risk FACTORS") == ["risk", "factors"]


def test_punctuation_is_dropped():
    assert tokenise("the U.S., and;") == ["the", "u", "s", "and"]


def test_empty_text_yields_no_tokens():
    assert tokenise("") == []


# --- BM25 ---------------------------------------------------------------------


def index() -> BM25Index:
    return BM25Index(CORPUS)


def test_exact_phrase_terms_rank_first():
    """The failure mode this whole module exists for."""
    hits = index().search("where are supplier manufacturing and assembly facilities located", k=3)
    assert hits[0][0].chunk_id == "supply"


def test_numeric_query_matches_the_figure():
    hits = index().search("416,161", k=2)
    assert hits[0][0].chunk_id == "sales"


def test_rare_terms_outrank_common_ones():
    """IDF: 'the Company' is in everything, 'liquidity' terms are not."""
    hits = index().search("marketable securities", k=2)
    assert hits[0][0].chunk_id == "liquidity"


def test_unmatched_query_returns_nothing():
    assert index().search("cryptocurrency mining rigs", k=5) == []


def test_empty_query_returns_nothing():
    assert index().search("", k=5) == []
    assert index().search("   ", k=5) == []


def test_empty_index_is_safe():
    assert BM25Index([]).search("anything", k=5) == []
    assert len(BM25Index([])) == 0


def test_zero_k_returns_nothing():
    assert index().search("supplier", k=0) == []


def test_scores_descend():
    hits = index().search("manufacturing", k=4)
    scores = [score for _, score in hits]
    assert scores == sorted(scores, reverse=True)


def test_filter_runs_before_scoring():
    """'Company' appears in both items; scoping to 7 must exclude the 1A chunks."""
    hits = index().search("Company net sales", k=5, where=lambda chunk: chunk.item == "7")
    assert hits, "the scoped subset does contain these terms"
    assert {chunk.item for chunk, _ in hits} == {"7"}


def test_filter_matching_nothing_returns_empty():
    assert index().search("manufacturing", k=5, where=lambda c: c.item == "99") == []


def test_vocabulary_excludes_the_provenance_prefix():
    """Indexing embed_text would put 'apple' in every document and kill its IDF."""
    built = index()
    assert "cryptocurrency" not in built._postings
    # "risk"/"factors" come only from section_title, which is not indexed.
    assert "factors" not in built._postings


# --- lexical retriever ----------------------------------------------------------


def test_lexical_retriever_ranks_from_one():
    hits = LexicalRetriever(CORPUS).search("manufacturing", k=3)
    assert [hit.rank for hit in hits] == list(range(1, len(hits) + 1))


def test_lexical_retriever_applies_scope():
    hits = LexicalRetriever(CORPUS).search(
        "Company net sales", k=5, scope=Scope(items=frozenset({"7"}))
    )
    assert hits
    assert {hit.chunk.item for hit in hits} == {"7"}


def test_lexical_retriever_ignores_blank_questions():
    assert LexicalRetriever(CORPUS).search("  ", k=5) == []


# --- hybrid fusion ----------------------------------------------------------------


class StubRetriever:
    """Returns a fixed ranking, so fusion can be tested without any model."""

    def __init__(self, ordering: list[tuple[str, float]]) -> None:
        self.ordering = ordering
        self.depths: list[int] = []

    def search(self, question, *, k=10, scope=None):
        self.depths.append(k)
        by_id = {chunk.chunk_id: chunk for chunk in CORPUS}
        return [
            Retrieved(chunk=by_id[chunk_id], score=score, rank=rank)
            for rank, (chunk_id, score) in enumerate(self.ordering[:k], start=1)
        ]


def test_rejects_unknown_fusion_method():
    with pytest.raises(ValueError, match="unknown fusion method"):
        HybridRetriever(StubRetriever([]), StubRetriever([]), method="magic")


def test_rejects_out_of_range_alpha():
    with pytest.raises(ValueError, match="alpha"):
        HybridRetriever(StubRetriever([]), StubRetriever([]), alpha=1.5)


def test_rrf_prefers_a_chunk_both_arms_rank():
    """Agreement across arms is the whole signal RRF uses."""
    dense = StubRetriever([("outsourcing", 0.9), ("supply", 0.5)])
    lexical = StubRetriever([("supply", 20.0), ("sales", 1.0)])
    hits = HybridRetriever(dense, lexical, method="rrf").search("q", k=3)
    assert hits[0].chunk.chunk_id == "supply", "ranked by both arms, so it wins"


def test_hybrid_rescues_a_chunk_the_dense_arm_buries():
    """The measured failure: dense put the answer at rank 18, lexical at rank 1."""
    dense = StubRetriever(
        [("outsourcing", 0.74), ("sales", 0.71), ("liquidity", 0.70), ("supply", 0.60)]
    )
    lexical = StubRetriever([("supply", 16.3), ("outsourcing", 16.2)])
    hits = HybridRetriever(dense, lexical, method="weighted", alpha=0.5).search("q", k=2)
    assert "supply" in {hit.chunk.chunk_id for hit in hits}


def test_both_arms_are_queried_deeper_than_k():
    """A chunk at rank 15 in one arm and rank 2 in the other is invisible at k."""
    dense = StubRetriever([("supply", 0.9)])
    lexical = StubRetriever([("supply", 9.0)])
    HybridRetriever(dense, lexical).search("q", k=3)
    assert dense.depths[0] > 3 and lexical.depths[0] > 3


def test_pool_depth_is_overridable():
    dense = StubRetriever([("supply", 0.9)])
    lexical = StubRetriever([("supply", 9.0)])
    HybridRetriever(dense, lexical, pool=7).search("q", k=2)
    assert dense.depths == [7]


def test_weighted_alpha_one_reproduces_the_dense_order():
    dense = StubRetriever([("sales", 0.9), ("supply", 0.1)])
    lexical = StubRetriever([("supply", 50.0)])
    hits = HybridRetriever(dense, lexical, method="weighted", alpha=1.0).search("q", k=2)
    assert hits[0].chunk.chunk_id == "sales"


def test_weighted_alpha_zero_reproduces_the_lexical_order():
    dense = StubRetriever([("sales", 0.9), ("supply", 0.1)])
    lexical = StubRetriever([("supply", 50.0)])
    hits = HybridRetriever(dense, lexical, method="weighted", alpha=0.0).search("q", k=2)
    assert hits[0].chunk.chunk_id == "supply"


def test_a_lone_hit_normalises_to_one_not_zero():
    """Min-max over a single element must not erase the only match there is."""
    dense = StubRetriever([])
    lexical = StubRetriever([("supply", 7.0)])
    hits = HybridRetriever(dense, lexical, method="weighted", alpha=0.5).search("q", k=2)
    assert hits[0].chunk.chunk_id == "supply"
    assert hits[0].score > 0


def test_hybrid_ranks_are_contiguous_from_one():
    dense = StubRetriever([("supply", 0.9), ("sales", 0.8)])
    lexical = StubRetriever([("liquidity", 5.0)])
    hits = HybridRetriever(dense, lexical).search("q", k=10)
    assert [hit.rank for hit in hits] == list(range(1, len(hits) + 1))


def test_hybrid_ignores_blank_questions():
    assert HybridRetriever(StubRetriever([]), StubRetriever([])).search(" ", k=5) == []
