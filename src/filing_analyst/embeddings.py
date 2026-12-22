"""Turning text into vectors.

Embeddings run locally on CPU. That is a cost decision as much as a technical
one: retrieval quality has to be measured over hundreds of queries, repeatedly,
while the chunker and the retriever change underneath it. Paying per call for
that would make the evaluation harness something you run rarely, and an
evaluation you run rarely is one you stop trusting.

Two implementations, behind one protocol:

``SentenceTransformerEmbedder``
    The real one. Note the asymmetry — BGE models are trained with an
    instruction prefix on the *query* side only. Embedding queries and passages
    identically is a quiet quality loss: nothing fails, recall is just worse
    than it should be, and the cause is invisible unless you knew to look.

``HashingEmbedder``
    Deterministic, dependency-free, meaningless. It exists so the chunker,
    store, retriever and harness can all be tested without a 2 GB torch wheel
    and a model download. It must never be used to produce a real number.
"""

from __future__ import annotations

import hashlib
import logging
from typing import Protocol, runtime_checkable

import numpy as np

log = logging.getLogger(__name__)

#: BGE models are trained to embed queries with this instruction and passages
#: without it. See the model card for BAAI/bge-*-en-v1.5.
BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "


@runtime_checkable
class Embedder(Protocol):
    """Anything that can turn text into unit-norm vectors."""

    @property
    def dimension(self) -> int: ...

    @property
    def name(self) -> str: ...

    def encode(self, texts: list[str], *, is_query: bool = False) -> np.ndarray: ...


class SentenceTransformerEmbedder:
    """Local sentence-transformers model, CPU by default."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        *,
        batch_size: int = 32,
        device: str | None = None,
    ) -> None:
        # Imported lazily so that ingestion, parsing and chunking stay usable
        # (and testable) without torch installed.
        from sentence_transformers import SentenceTransformer

        self._model_name = model_name
        self._model = SentenceTransformer(model_name, device=device)
        self._batch_size = batch_size
        self._dimension = int(self._model.get_sentence_embedding_dimension())
        self._wants_query_instruction = "bge" in model_name.lower()

    @property
    def dimension(self) -> int:
        return self._dimension

    @property
    def name(self) -> str:
        return self._model_name

    def encode(self, texts: list[str], *, is_query: bool = False) -> np.ndarray:
        if not texts:
            return np.zeros((0, self._dimension), dtype=np.float32)
        prepared = texts
        if is_query and self._wants_query_instruction:
            prepared = [BGE_QUERY_INSTRUCTION + text for text in texts]
        vectors = self._model.encode(
            prepared,
            batch_size=self._batch_size,
            normalize_embeddings=True,
            show_progress_bar=len(prepared) > 256,
            convert_to_numpy=True,
        )
        return np.asarray(vectors, dtype=np.float32)


class HashingEmbedder:
    """Deterministic pseudo-embeddings. For tests only — carries no meaning."""

    def __init__(self, dimension: int = 64) -> None:
        self._dimension = dimension

    @property
    def dimension(self) -> int:
        return self._dimension

    @property
    def name(self) -> str:
        return f"hashing-{self._dimension}"

    def encode(self, texts: list[str], *, is_query: bool = False) -> np.ndarray:
        if not texts:
            return np.zeros((0, self._dimension), dtype=np.float32)
        out = np.zeros((len(texts), self._dimension), dtype=np.float32)
        for row, text in enumerate(texts):
            for token in text.lower().split():
                digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
                out[row, int.from_bytes(digest, "big") % self._dimension] += 1.0
        return unit_normalise(out)


def unit_normalise(matrix: np.ndarray) -> np.ndarray:
    """Scale each row to unit length, leaving all-zero rows alone.

    Cosine similarity is a dot product only when both sides are unit-norm, so
    this is a correctness requirement of the store, not a tidying step.
    """
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (matrix / norms).astype(np.float32)
