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

from collections.abc import Callable
from dataclasses import dataclass, field

from filing_analyst.chunking import Chunk
from filing_analyst.embeddings import Embedder
from filing_analyst.store import VectorStore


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
