from __future__ import annotations

import numpy as np
import pytest

from filing_analyst.chunking import Chunk
from filing_analyst.embeddings import HashingEmbedder, unit_normalise
from filing_analyst.retrieval import DenseRetriever, Scope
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
        item="1A",
        part="I",
        section_title="Risk Factors",
        index=0,
        char_start=0,
        char_end=len(text),
    )
    kwargs.update(overrides)
    return Chunk(**kwargs)


CORPUS = [
    make_chunk("a", "supply chain concentration in asia manufacturing", item="1A"),
    make_chunk("b", "revenue increased due to higher iphone net sales", item="7"),
    make_chunk("c", "interest rate risk and foreign exchange exposure", item="7A"),
    make_chunk(
        "d",
        "revenue increased due to higher iphone net sales",
        item="7",
        accession="0000320193-24-000123",
        report_date="2024-09-28",
    ),
]


def build_store() -> tuple[NumpyStore, HashingEmbedder]:
    embedder = HashingEmbedder(dimension=64)
    store = NumpyStore(embedder.dimension, embedder_name=embedder.name)
    store.add(CORPUS, embedder.encode([chunk.embed_text for chunk in CORPUS]))
    return store, embedder


# --- normalisation -----------------------------------------------------------


def test_unit_normalise_produces_unit_rows():
    matrix = unit_normalise(np.array([[3.0, 4.0], [1.0, 0.0]], dtype=np.float32))
    assert np.allclose(np.linalg.norm(matrix, axis=1), 1.0)


def test_unit_normalise_leaves_zero_rows_alone():
    """A zero row has no direction; scaling it would divide by zero."""
    matrix = unit_normalise(np.zeros((1, 4), dtype=np.float32))
    assert np.all(matrix == 0)


def test_hashing_embedder_is_deterministic():
    embedder = HashingEmbedder()
    assert np.array_equal(embedder.encode(["abc def"]), embedder.encode(["abc def"]))


def test_encoding_nothing_returns_the_right_shape():
    embedder = HashingEmbedder(dimension=16)
    assert embedder.encode([]).shape == (0, 16)


# --- store -------------------------------------------------------------------


def test_add_rejects_count_mismatch():
    store = NumpyStore(8)
    with pytest.raises(ValueError, match="would attach the wrong text"):
        store.add(CORPUS[:2], np.zeros((1, 8), dtype=np.float32))


def test_add_rejects_dimension_mismatch():
    store = NumpyStore(8)
    with pytest.raises(ValueError, match="dimensional"):
        store.add(CORPUS[:1], np.zeros((1, 16), dtype=np.float32))


def test_search_on_empty_store_returns_nothing():
    assert NumpyStore(8).search(np.zeros(8, dtype=np.float32)) == []


def test_search_rejects_wrong_query_dimension():
    store, _ = build_store()
    with pytest.raises(ValueError, match="query is"):
        store.search(np.zeros(3, dtype=np.float32))


def test_search_returns_scores_in_descending_order():
    store, embedder = build_store()
    hits = store.search(embedder.encode(["iphone net sales"], is_query=True)[0], k=4)
    scores = [score for _, score in hits]
    assert scores == sorted(scores, reverse=True)


def test_k_larger_than_corpus_is_safe():
    store, embedder = build_store()
    hits = store.search(embedder.encode(["anything"], is_query=True)[0], k=99)
    assert len(hits) == len(CORPUS)


def test_filter_runs_before_scoring():
    """k results must come from inside the requested scope, not be trimmed after."""
    store, embedder = build_store()
    hits = store.search(
        embedder.encode(["revenue"], is_query=True)[0],
        k=2,
        where=lambda chunk: chunk.item == "7A",
    )
    assert len(hits) == 1
    assert hits[0][0].item == "7A"


def test_filter_matching_nothing_returns_empty():
    store, embedder = build_store()
    hits = store.search(
        embedder.encode(["revenue"], is_query=True)[0],
        k=5,
        where=lambda chunk: chunk.item == "99",
    )
    assert hits == []


# --- persistence --------------------------------------------------------------


def test_index_round_trips(tmp_path):
    store, embedder = build_store()
    store.save(tmp_path / "index")
    reloaded = NumpyStore.load(tmp_path / "index")

    assert len(reloaded) == len(store)
    assert reloaded.dimension == store.dimension
    assert reloaded.embedder_name == embedder.name

    query = embedder.encode(["interest rate risk"], is_query=True)[0]
    before = [c.chunk_id for c, _ in store.search(query, k=3)]
    after = [c.chunk_id for c, _ in reloaded.search(query, k=3)]
    assert before == after


def test_stale_index_format_is_refused(tmp_path):
    store, _ = build_store()
    store.save(tmp_path / "index")
    meta = tmp_path / "index" / "index.json"
    meta.write_text(meta.read_text().replace('"format_version": 1', '"format_version": 0'))
    with pytest.raises(ValueError, match="Rebuild it"):
        NumpyStore.load(tmp_path / "index")


def test_truncated_index_is_refused(tmp_path):
    store, _ = build_store()
    store.save(tmp_path / "index")
    chunks_file = tmp_path / "index" / "chunks.jsonl"
    lines = chunks_file.read_text(encoding="utf-8").splitlines()
    chunks_file.write_text("\n".join(lines[:-1]), encoding="utf-8")
    with pytest.raises(ValueError, match="but .* vectors"):
        NumpyStore.load(tmp_path / "index")


# --- scope ---------------------------------------------------------------------


def test_empty_scope_compiles_to_no_predicate():
    assert Scope().as_predicate() is None
    assert Scope().is_empty


def test_scope_filters_by_item_case_insensitively():
    predicate = Scope(items=frozenset({"7a"})).as_predicate()
    assert predicate(CORPUS[2]) is True
    assert predicate(CORPUS[1]) is False


def test_scope_filters_by_accession():
    predicate = Scope(accessions=frozenset({"0000320193-24-000123"})).as_predicate()
    assert predicate(CORPUS[3]) is True
    assert predicate(CORPUS[1]) is False


def test_scope_date_bounds_exclude_undated_chunks():
    """An undated chunk cannot be shown to satisfy a date bound, so it is excluded."""
    undated = make_chunk("e", "some text here", report_date=None)
    predicate = Scope(report_date_from="2025-01-01").as_predicate()
    assert predicate(undated) is False
    assert predicate(CORPUS[1]) is True


def test_scope_company_match_is_case_insensitive():
    predicate = Scope(companies=frozenset({"apple inc."})).as_predicate()
    assert predicate(CORPUS[0]) is True


# --- retriever -------------------------------------------------------------------


def test_retriever_ranks_from_one():
    store, embedder = build_store()
    hits = DenseRetriever(store, embedder).search("iphone net sales", k=3)
    assert [hit.rank for hit in hits] == [1, 2, 3]


def test_retriever_applies_scope():
    store, embedder = build_store()
    hits = DenseRetriever(store, embedder).search(
        "revenue", k=5, scope=Scope(accessions=frozenset({"0000320193-25-000079"}))
    )
    assert {hit.chunk.accession for hit in hits} == {"0000320193-25-000079"}


def test_blank_question_returns_nothing():
    store, embedder = build_store()
    assert DenseRetriever(store, embedder).search("   ", k=5) == []


def test_retriever_uses_the_query_side_encoding():
    """BGE models prefix queries only. The retriever must pass is_query through."""
    store, _ = build_store()
    seen: list[bool] = []

    class Spy(HashingEmbedder):
        def encode(self, texts, *, is_query=False):
            seen.append(is_query)
            return super().encode(texts, is_query=is_query)

    DenseRetriever(store, Spy(64)).search("anything", k=1)
    assert seen == [True]
