"""BM25 keyword search."""

import json
import re
from pathlib import Path

import bm25s
import numpy as np

from rag.schema import Chunk, SearchResult


def tokenize(text: str) -> list[str]:
    """Lower-case letters and digits only, as in the report."""
    return re.findall(r"[a-z0-9]+", text.lower())


class BM25Index:
    def __init__(self, model: bm25s.BM25, chunk_ids: list[str]):
        self._model = model
        self._chunk_ids = chunk_ids

    @classmethod
    def build(cls, chunks: list[Chunk], k1: float = 0.9, b: float = 0.4) -> "BM25Index":
        model = bm25s.BM25(k1=k1, b=b)
        model.index([tokenize(c.search_text) for c in chunks], show_progress=False)
        return cls(model, [c.id for c in chunks])

    def search(self, query: str, depth: int = 100) -> list[SearchResult]:
        """Best matches first. Chunks sharing no words with the query are left out."""
        known = [t for t in tokenize(query) if t in self._model.vocab_dict]
        if not known:
            return []
        scores = self._model.get_scores(known)
        best = np.argsort(-scores, kind="stable")[:depth]
        return [SearchResult(self._chunk_ids[i], float(scores[i])) for i in best if scores[i] > 0]

    def save(self, folder: str | Path) -> None:
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        self._model.save(str(folder))
        (folder / "chunk_ids.json").write_text(json.dumps(self._chunk_ids), encoding="utf-8")

    @classmethod
    def load(cls, folder: str | Path) -> "BM25Index":
        folder = Path(folder)
        chunk_ids = json.loads((folder / "chunk_ids.json").read_text(encoding="utf-8"))
        return cls(bm25s.BM25.load(str(folder)), chunk_ids)
