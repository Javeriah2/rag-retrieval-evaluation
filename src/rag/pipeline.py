"""Question in, sourced answer out: search, route, then generate."""

import json
import time
from dataclasses import dataclass
from pathlib import Path

from rag.generation import Answer, generate
from rag.retrieval.bm25 import BM25Index
from rag.retrieval.dense import DenseIndex, SentenceEncoder
from rag.retrieval.fusion import rrf
from rag.retrieval.router import Router
from rag.schema import Chunk

METHODS = ("router", "hybrid", "dense", "bm25")


@dataclass(frozen=True)
class Retrieved:
    chunks: list[Chunk]
    method: str  # the search that supplied the passages
    seconds: float


@dataclass(frozen=True)
class Response:
    answer: Answer
    retrieved: Retrieved
    generation_seconds: float


class Pipeline:
    def __init__(self, bm25, dense, router, chunks: dict[str, Chunk], config: dict):
        self._bm25 = bm25
        self._dense = dense
        self._router = router
        self._chunks = chunks
        self._config = config

    @classmethod
    def load(cls, config: dict, root: Path = Path(".")) -> "Pipeline":
        corpus = json.loads((root / "data/corpus.json").read_text(encoding="utf-8"))
        chunks = {i: Chunk(i, doc["text"], title=doc["title"]) for i, doc in corpus.items()}
        dense = config["dense"]
        encoder = SentenceEncoder(dense["model"], dense["max_seq_length"], dense["batch_size"])
        return cls(
            BM25Index.load(root / "indexes/bm25"),
            DenseIndex.load(root / "indexes/dense", encoder),
            Router.load(root / "models/router.joblib"),
            chunks,
            config,
        )

    def retrieve(self, question: str, method: str = "router") -> Retrieved:
        if method not in METHODS:
            raise ValueError(f"Unknown method {method!r}. Choose from {METHODS}")
        depth = self._config["retrieval"]["depth"]
        start = time.perf_counter()
        bm25 = self._bm25.search(question, depth) if method != "dense" else []
        dense = self._dense.search(question, depth) if method != "bm25" else []
        if method == "router":
            method = self._router.choose(question, bm25, dense)
        if method == "hybrid":
            results = rrf([bm25, dense], k=self._config["fusion"]["k"])
        else:
            results = dense if method == "dense" else bm25
        top = results[: self._config["generation"]["passages"]]
        chunks = [self._chunks[r.chunk_id] for r in top]
        return Retrieved(chunks, method, time.perf_counter() - start)

    def ask(self, question: str, method: str = "router") -> Response:
        retrieved = self.retrieve(question, method)
        start = time.perf_counter()
        answer = generate(question, retrieved.chunks, self._config["generation"]["model"])
        return Response(answer, retrieved, time.perf_counter() - start)
