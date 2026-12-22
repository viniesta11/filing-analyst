"""Dense retrieval over the chunk index.

Dense-only, on purpose. Hybrid search (BM25 alongside the vectors) and reranking
are the next stage, and adding them now would mean never knowing what either was
worth: the baseline has to be measured first or every later improvement is
asserted rather than demonstrated.

Scope is a first-class argument rather than something stuffed into the query
string. "Apple's risk factors in FY25" written as text asks the embedding model
to encode a filter, which it does unreliably; expressed as a predicate it is
exact, and it keeps the budget of ``k`` results inside the scope that was asked
for.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

from filing_analyst.chunking import Chunk
from filing_analyst.embeddings import Embedder
from filing_analyst.lexical import BM25Index
from filing_analyst.store import VectorStore

#: Reciprocal Rank Fusion's damping constant. 60 is the value from the original
#: paper and is deliberately large relative to k: it flattens the difference
#: between ranks 1 and 2 so that a single arm's confident top hit cannot
#: dominate a chunk that both arms rank respectably.
DEFAULT_RRF_K = 60


@dataclass(frozen=True)
class Scope:
    """A metadata filter over the corpus. Empty fields mean "no constraint"."""

    companies: frozenset[str] = field(default_factory=frozenset)
    ciks: frozenset[int] = field(default_factory=frozenset)
    forms: frozenset[str] = field(default_factory=frozenset)
    items: frozenset[str] = field(default_factory=frozenset)
    accessions: frozenset[str] = field(default_factory=frozenset)
    report_date_from: str | None = None
    report_date_to: str | None = None

    @property
    def is_empty(self) -> bool:
        return not any(
            [
                self.companies,
                self.ciks,
                self.forms,
                self.items,
                self.accessions,
                self.report_date_from,
                self.report_date_to,
            ]
        )

    def as_predicate(self) -> Callable[[Chunk], bool] | None:
        """Compile to a predicate, or ``None`` when unconstrained."""
        if self.is_empty:
            return None

        companies = {name.casefold() for name in self.companies}
        items = {item.upper() for item in self.items}
        forms = {form.upper() for form in self.forms}

        def predicate(chunk: Chunk) -> bool:
            if companies and chunk.company.casefold() not in companies:
                return False
            if self.ciks and chunk.cik not in self.ciks:
                return False
            if forms and chunk.form.upper() not in forms:
                return False
            if items and chunk.item.upper() not in items:
                return False
            if self.accessions and chunk.accession not in self.accessions:
                return False
            # Date bounds compare ISO strings, which order lexicographically.
            # An undated chunk is excluded when a bound is set rather than
            # silently admitted.
            if self.report_date_from or self.report_date_to:
                if not chunk.report_date:
                    return False
                if self.report_date_from and chunk.report_date < self.report_date_from:
                    return False
                if self.report_date_to and chunk.report_date > self.report_date_to:
                    return False
            return True

        return predicate


@dataclass(frozen=True)
class Retrieved:
    """One search hit."""

    chunk: Chunk
    score: float
    rank: int

    @property
    def citation(self) -> str:
        return self.chunk.citation


@runtime_checkable
class Retriever(Protocol):
    """Anything that answers a question with ranked chunks."""

    def search(
        self, question: str, *, k: int = 10, scope: Scope | None = None
    ) -> list[Retrieved]: ...


class DenseRetriever:
    """Embeds the question and returns the nearest chunks."""

    def __init__(self, store: VectorStore, embedder: Embedder) -> None:
        self.store = store
        self.embedder = embedder

    def search(
        self, question: str, *, k: int = 10, scope: Scope | None = None
    ) -> list[Retrieved]:
        """Retrieve up to ``k`` chunks for ``question``.

        Args:
            question: The analyst's question, verbatim.
            k: How many chunks to return.
            scope: Optional metadata filter.
        """
        if not question.strip():
            return []
        # is_query matters: BGE models embed queries with an instruction prefix
        # that passages do not get.
        vector = self.embedder.encode([question], is_query=True)[0]
        predicate = scope.as_predicate() if scope else None
        hits = self.store.search(vector, k=k, where=predicate)
        return [
            Retrieved(chunk=chunk, score=score, rank=rank)
            for rank, (chunk, score) in enumerate(hits, start=1)
        ]


class LexicalRetriever:
    """BM25 over the same chunks, for the questions embeddings answer badly."""

    def __init__(self, chunks: Sequence[Chunk], **bm25_kwargs) -> None:
        self.index = BM25Index(chunks, **bm25_kwargs)

    def search(
        self, question: str, *, k: int = 10, scope: Scope | None = None
    ) -> list[Retrieved]:
        if not question.strip():
            return []
        predicate = scope.as_predicate() if scope else None
        hits = self.index.search(question, k=k, where=predicate)
        return [
            Retrieved(chunk=chunk, score=score, rank=rank)
            for rank, (chunk, score) in enumerate(hits, start=1)
        ]


class HybridRetriever:
    """Fuses a dense and a lexical ranking.

    Two fusion methods, because the choice is an empirical question and the
    harness is here to settle it:

    ``rrf``
        Reciprocal Rank Fusion. Uses only each arm's *ranks*, so it needs no
        score calibration at all. This matters more than it sounds: cosine
        similarities sit in a narrow band near 0.7 while BM25 scores are
        unbounded and scale with query length, so the two are not on any
        common footing. RRF sidesteps that entirely.

    ``weighted``
        Min-max normalises each arm's scores within the retrieved pool, then
        takes a weighted sum. Keeps magnitude information that RRF discards —
        a chunk the dense arm is *far* more confident about than its neighbour
        can still win — at the cost of normalising over a pool whose range
        varies per query.

    Both arms are queried deeper than ``k`` (see ``pool``), because a chunk that
    lands at rank 15 in one arm and rank 2 in the other is exactly the case
    fusion exists to rescue, and it is invisible if each arm only reports ``k``.
    """

    def __init__(
        self,
        dense: Retriever,
        lexical: Retriever,
        *,
        method: str = "rrf",
        rrf_k: int = DEFAULT_RRF_K,
        alpha: float = 0.5,
        pool: int | None = None,
    ) -> None:
        if method not in {"rrf", "weighted"}:
            raise ValueError(f"unknown fusion method {method!r}; use 'rrf' or 'weighted'")
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha must be between 0 and 1")
        self.dense = dense
        self.lexical = lexical
        self.method = method
        self.rrf_k = rrf_k
        self.alpha = alpha
        self.pool = pool

    def search(
        self, question: str, *, k: int = 10, scope: Scope | None = None
    ) -> list[Retrieved]:
        if not question.strip():
            return []
        depth = self.pool or max(k * 4, 20)
        dense_hits = self.dense.search(question, k=depth, scope=scope)
        lexical_hits = self.lexical.search(question, k=depth, scope=scope)

        if self.method == "rrf":
            fused = self._fuse_by_rank(dense_hits, lexical_hits)
        else:
            fused = self._fuse_by_score(dense_hits, lexical_hits)

        ordered = sorted(fused.items(), key=lambda pair: -pair[1][1])[:k]
        return [
            Retrieved(chunk=chunk, score=score, rank=rank)
            for rank, (_, (chunk, score)) in enumerate(ordered, start=1)
        ]

    def _fuse_by_rank(
        self, dense_hits: list[Retrieved], lexical_hits: list[Retrieved]
    ) -> dict[str, tuple[Chunk, float]]:
        fused: dict[str, tuple[Chunk, float]] = {}
        for hits in (dense_hits, lexical_hits):
            for hit in hits:
                key = hit.chunk.chunk_id
                contribution = 1.0 / (self.rrf_k + hit.rank)
                existing = fused.get(key)
                fused[key] = (
                    hit.chunk,
                    (existing[1] if existing else 0.0) + contribution,
                )
        return fused

    def _fuse_by_score(
        self, dense_hits: list[Retrieved], lexical_hits: list[Retrieved]
    ) -> dict[str, tuple[Chunk, float]]:
        dense_norm = _min_max(dense_hits)
        lexical_norm = _min_max(lexical_hits)
        chunks = {hit.chunk.chunk_id: hit.chunk for hit in dense_hits + lexical_hits}
        fused: dict[str, tuple[Chunk, float]] = {}
        for key, chunk in chunks.items():
            score = self.alpha * dense_norm.get(key, 0.0) + (1.0 - self.alpha) * (
                lexical_norm.get(key, 0.0)
            )
            fused[key] = (chunk, score)
        return fused


def _min_max(hits: list[Retrieved]) -> dict[str, float]:
    """Scale a ranking's scores into [0, 1] within its own pool.

    A single hit normalises to 1.0 rather than 0.0: it is the best of its
    ranking, and a lone lexical match is often the whole point.
    """
    if not hits:
        return {}
    scores = [hit.score for hit in hits]
    low, high = min(scores), max(scores)
    if high == low:
        return {hit.chunk.chunk_id: 1.0 for hit in hits}
    span = high - low
    return {hit.chunk.chunk_id: (hit.score - low) / span for hit in hits}
