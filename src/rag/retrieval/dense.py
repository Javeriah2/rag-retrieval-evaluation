"""Dense (meaning-based) search. Works with the base or the fine-tuned model."""

import json
from pathlib import Path
from typing import Protocol

import numpy as np

from rag.schema import Chunk, SearchResult


class Encoder(Protocol):
    name: str

    def encode(self, texts: list[str]) -> np.ndarray:
        """Return one unit-length vector per text."""


class SentenceEncoder:
    """A sentence-transformers model, given as a Hugging Face name or a local folder."""

    def __init__(self, name: str, max_seq_length: int = 512, batch_size: int = 64):
        from sentence_transformers import SentenceTransformer  # slow import, so only when needed

        self.name = name
        self._batch_size = batch_size
        self._model = SentenceTransformer(name)
        self._model.max_seq_length = max_seq_length

    def encode(self, texts: list[str]) -> np.ndarray:
        return self._model.encode(
            texts, batch_size=self._batch_size, normalize_embeddings=True, convert_to_numpy=True
        )


class DenseIndex:
    """Exact cosine search over vectors held in memory."""

    def __init__(self, encoder: Encoder, vectors: np.ndarray, chunk_ids: list[str]):
        self._encoder = encoder
        self._vectors = vectors
        self._chunk_ids = chunk_ids

    @classmethod
    def build(cls, chunks: list[Chunk], encoder: Encoder) -> "DenseIndex":
        vectors = encoder.encode([c.search_text for c in chunks])
        return cls(encoder, vectors, [c.id for c in chunks])

    def search(self, query: str, depth: int = 100) -> list[SearchResult]:
        return self.search_many([query], depth)[0]

    def search_many(self, queries: list[str], depth: int = 100) -> list[list[SearchResult]]:
        query_vectors = self._encoder.encode(queries)
        results = []
        for start in range(0, len(queries), 256):  # in batches, to keep memory small
            for scores in query_vectors[start : start + 256] @ self._vectors.T:
                best = np.argsort(-scores, kind="stable")[:depth]
                results.append([SearchResult(self._chunk_ids[i], float(scores[i])) for i in best])
        return results

    def save(self, folder: str | Path) -> None:
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        np.save(folder / "vectors.npy", self._vectors)
        meta = {"model": self._encoder.name, "chunk_ids": self._chunk_ids}
        (folder / "meta.json").write_text(json.dumps(meta), encoding="utf-8")

    @classmethod
    def load(cls, folder: str | Path, encoder: Encoder) -> "DenseIndex":
        folder = Path(folder)
        meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
        if meta["model"] != encoder.name:
            # Vectors from different models are not comparable, so results would be nonsense.
            raise ValueError(
                f"Index was built with {meta['model']!r}, not {encoder.name!r}. Rebuild it."
            )
        return cls(encoder, np.load(folder / "vectors.npy"), meta["chunk_ids"])
