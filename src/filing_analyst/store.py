"""The vector store.

Deliberately a brute-force NumPy index, not a vector database.

At this project's scale a filing produces a few hundred chunks, so a handful of
companies across several years is on the order of 10,000 vectors of 384
dimensions — about 15 MB. Exact cosine search over that is a single matrix
multiply in a few milliseconds, and it is *exact*: there is no recall loss to
confound the retrieval metrics while the chunker is still changing. An
approximate index would add a dependency, an index-build step, and a tuning
parameter that silently trades away the very number being measured.

What matters is that the choice is reversible, so ``VectorStore`` is a protocol
and the brute-force implementation is one of its satisfiers. When the corpus
outgrows it, the metrics will say so, and only this file changes.

Metadata filtering is first-class rather than bolted on, because an analyst's
question is nearly always scoped — one company, one form, one section. Filtering
before scoring also means the budget of ``k`` results is spent inside the scope
that was asked for.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np

from filing_analyst.chunking import Chunk

log = logging.getLogger(__name__)

#: Bumped when the on-disk layout changes, so a stale index fails loudly rather
#: than being read as if it were current.
INDEX_FORMAT_VERSION = 1


@runtime_checkable
class VectorStore(Protocol):
    """A searchable collection of embedded chunks."""

    def add(self, chunks: Sequence[Chunk], vectors: np.ndarray) -> None: ...

    def search(
        self,
        query_vector: np.ndarray,
        *,
        k: int = 10,
        where: Callable[[Chunk], bool] | None = None,
    ) -> list[tuple[Chunk, float]]: ...

    def __len__(self) -> int: ...


class NumpyStore:
    """Exact cosine search over an in-memory matrix."""

    def __init__(self, dimension: int, *, embedder_name: str = "") -> None:
        self.dimension = dimension
        self.embedder_name = embedder_name
        self._chunks: list[Chunk] = []
        self._matrix = np.zeros((0, dimension), dtype=np.float32)

    def __len__(self) -> int:
        return len(self._chunks)

    @property
    def chunks(self) -> list[Chunk]:
        return list(self._chunks)

    def add(self, chunks: Sequence[Chunk], vectors: np.ndarray) -> None:
        """Append chunks and their vectors.

        Raises:
            ValueError: if the counts or the dimension do not line up. Silently
                accepting a mismatch would misattribute every later result.
        """
        if len(chunks) != len(vectors):
            raise ValueError(
                f"{len(chunks)} chunks but {len(vectors)} vectors — a mismatch here "
                "would attach the wrong text to every score"
            )
        if len(chunks) == 0:
            return
        if vectors.shape[1] != self.dimension:
            raise ValueError(
                f"vectors are {vectors.shape[1]}-dimensional, store is {self.dimension}"
            )
        self._chunks.extend(chunks)
        self._matrix = np.vstack([self._matrix, np.asarray(vectors, dtype=np.float32)])

    def search(
        self,
        query_vector: np.ndarray,
        *,
        k: int = 10,
        where: Callable[[Chunk], bool] | None = None,
    ) -> list[tuple[Chunk, float]]:
        """Return the ``k`` closest chunks, best first.

        Args:
            query_vector: A unit-norm vector of the store's dimension.
            k: How many results to return.
            where: Optional predicate. Chunks are filtered *before* scoring, so
                ``k`` results come from inside the requested scope.
        """
        if len(self._chunks) == 0 or k <= 0:
            return []

        query = np.asarray(query_vector, dtype=np.float32).reshape(-1)
        if query.shape[0] != self.dimension:
            raise ValueError(
                f"query is {query.shape[0]}-dimensional, store is {self.dimension}"
            )

        if where is None:
            candidates = np.arange(len(self._chunks))
        else:
            candidates = np.array(
                [i for i, chunk in enumerate(self._chunks) if where(chunk)], dtype=int
            )
            if candidates.size == 0:
                return []

        # Both sides are unit-norm, so the dot product is the cosine.
        scores = self._matrix[candidates] @ query
        take = min(k, scores.shape[0])
        # argpartition for the top-k, then sort only those.
        top = np.argpartition(-scores, take - 1)[:take]
        top = top[np.argsort(-scores[top])]
        return [(self._chunks[candidates[i]], float(scores[i])) for i in top]

    # --- persistence ---------------------------------------------------------

    def save(self, directory: Path) -> None:
        """Write the index to ``directory``."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / "vectors.npy", self._matrix)
        (directory / "chunks.jsonl").write_text(
            "\n".join(json.dumps(asdict(chunk)) for chunk in self._chunks),
            encoding="utf-8",
        )
        (directory / "index.json").write_text(
            json.dumps(
                {
                    "format_version": INDEX_FORMAT_VERSION,
                    "dimension": self.dimension,
                    "embedder": self.embedder_name,
                    "count": len(self._chunks),
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, directory: Path) -> NumpyStore:
        """Read an index written by :meth:`save`.

        Raises:
            ValueError: if the on-disk format is from another version, or the
                vector count disagrees with the chunk count.
        """
        directory = Path(directory)
        meta = json.loads((directory / "index.json").read_text(encoding="utf-8"))
        if meta.get("format_version") != INDEX_FORMAT_VERSION:
            raise ValueError(
                f"index at {directory} is format {meta.get('format_version')}, "
                f"this build reads {INDEX_FORMAT_VERSION}. Rebuild it."
            )

        store = cls(int(meta["dimension"]), embedder_name=str(meta.get("embedder", "")))
        matrix = np.load(directory / "vectors.npy")
        raw = (directory / "chunks.jsonl").read_text(encoding="utf-8").strip()
        rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
        if len(rows) != len(matrix):
            raise ValueError(
                f"index at {directory} has {len(rows)} chunks but {len(matrix)} vectors"
            )
        store._chunks = [_chunk_from_dict(row) for row in rows]
        store._matrix = np.asarray(matrix, dtype=np.float32)
        return store


def _chunk_from_dict(row: dict[str, Any]) -> Chunk:
    allowed = Chunk.__dataclass_fields__.keys()
    return Chunk(**{key: value for key, value in row.items() if key in allowed})
