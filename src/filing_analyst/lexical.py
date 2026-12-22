"""BM25 lexical retrieval.

The dense baseline missed exactly one question, and it missed it for a
structural reason rather than a tuning one: the fact *"...are located outside
the U.S."* sits mid-paragraph inside a risk factor that is mostly about
international operations and economic conditions. The sentence carries almost
none of that chunk's semantic weight, so the embedding puts it at rank 18 while
ranking genuinely on-topic passages about outsourcing partners above it.

A term-frequency method has the opposite failure mode. It cannot tell that
"supplier facilities" and "outsourcing partners" are related, but it has no
difficulty at all finding the chunk that literally contains the words the
question used. The two methods fail in different places, which is the only
reason combining them is worth anything.

Implemented here rather than taken from a library, for two reasons. It is about
sixty lines, so the dependency would cost more than it saves. And the
tokeniser has to be *this* tokeniser: filings are full of figures like
``416,161`` and ``132.4``, and a tokeniser that splits on every punctuation mark
turns those into ``416`` and ``161`` — which both destroys the match and
silently pollutes the term statistics with meaningless unigrams.
"""

from __future__ import annotations

import math
import re
from collections import defaultdict
from collections.abc import Callable, Sequence

import numpy as np

from filing_analyst.chunking import Chunk

#: Words, and numbers with internal separators kept intact (``416,161``,
#: ``132.4``, ``13a-15(e)`` reduces to ``13a`` + ``15`` + ``e``, which is fine).
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)*")

#: Saturation point for term frequency. 1.2 is the usual default: it means a
#: term appearing ten times counts only a little more than one appearing twice,
#: which matters in filings where boilerplate repeats a phrase constantly.
DEFAULT_K1 = 1.2
#: Length normalisation. 0.75 partially penalises long documents; chunks here
#: are near-uniform in length so this has limited effect, but leaving it at the
#: standard value keeps the implementation comparable to any other BM25.
DEFAULT_B = 0.75


def tokenise(text: str) -> list[str]:
    """Lowercase and split into terms, preserving numeric separators."""
    return _TOKEN_RE.findall(text.casefold())


class BM25Index:
    """Okapi BM25 over a fixed collection of chunks."""

    def __init__(
        self,
        chunks: Sequence[Chunk],
        *,
        k1: float = DEFAULT_K1,
        b: float = DEFAULT_B,
    ) -> None:
        self.chunks = list(chunks)
        self.k1 = k1
        self.b = b

        self._postings: dict[str, dict[int, int]] = defaultdict(dict)
        self._lengths = np.zeros(len(self.chunks), dtype=np.float32)

        for index, chunk in enumerate(self.chunks):
            # The lexical side indexes the verbatim text, not embed_text: the
            # provenance prefix would add "Apple Inc. 10-K Item 1A Risk Factors"
            # to every document, inflating the document frequency of exactly the
            # terms a scoped query uses and flattening their IDF to nothing.
            terms = tokenise(chunk.text)
            self._lengths[index] = len(terms)
            counts: dict[str, int] = defaultdict(int)
            for term in terms:
                counts[term] += 1
            for term, count in counts.items():
                self._postings[term][index] = count

        self._average_length = float(self._lengths.mean()) if len(self.chunks) else 0.0
        total = len(self.chunks)
        self._idf = {
            term: math.log(1.0 + (total - len(postings) + 0.5) / (len(postings) + 0.5))
            for term, postings in self._postings.items()
        }

    def __len__(self) -> int:
        return len(self.chunks)

    @property
    def vocabulary_size(self) -> int:
        return len(self._postings)

    def search(
        self,
        question: str,
        *,
        k: int = 10,
        where: Callable[[Chunk], bool] | None = None,
    ) -> list[tuple[Chunk, float]]:
        """Return the ``k`` best-scoring chunks, best first.

        Scores are raw BM25 and are **not** comparable across queries — a long
        query scores higher simply by having more terms. Anything combining
        these with dense scores has to rank-normalise first.
        """
        terms = tokenise(question)
        if not terms or not self.chunks or k <= 0:
            return []

        if where is None:
            allowed = None
        else:
            allowed = {i for i, chunk in enumerate(self.chunks) if where(chunk)}
            if not allowed:
                return []

        scores: dict[int, float] = defaultdict(float)
        for term in terms:
            postings = self._postings.get(term)
            if not postings:
                continue
            idf = self._idf[term]
            for index, frequency in postings.items():
                if allowed is not None and index not in allowed:
                    continue
                length_norm = 1.0 - self.b + self.b * (
                    self._lengths[index] / self._average_length
                    if self._average_length
                    else 1.0
                )
                scores[index] += idf * (
                    frequency * (self.k1 + 1.0) / (frequency + self.k1 * length_norm)
                )

        if not scores:
            return []
        ranked = sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))[:k]
        return [(self.chunks[index], float(score)) for index, score in ranked]
