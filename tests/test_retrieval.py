import numpy as np
import pytest

from rag.evaluation.retrieval import score
from rag.retrieval.bm25 import BM25Index, tokenize
from rag.retrieval.dense import DenseIndex
from rag.retrieval.fusion import rrf
from rag.schema import Chunk, SearchResult

CHUNKS = [
    Chunk("cats", "Cats sleep for most of the day.", title="Cats"),
    Chunk("bm25", "BM25 ranks documents by matching words.", title="Lexical search"),
    Chunk("empty", ""),
    Chunk("dense", "Dense retrieval compares embeddings.", title="Semantic search"),
]


class FakeEncoder:
    """Counts a few known words, so tests need no model download."""

    WORDS = ("cats", "bm25", "dense", "search")

    def __init__(self, name="fake"):
        self.name = name

    def encode(self, texts):
        counts = np.array([[tokenize(t).count(w) for w in self.WORDS] for t in texts], dtype=float)
        return counts / np.maximum(np.linalg.norm(counts, axis=1, keepdims=True), 1e-9)


def ranked(*ids):
    return [SearchResult(chunk_id, 1.0) for chunk_id in ids]


def test_tokenize_keeps_lowercase_letters_and_digits():
    assert tokenize("BM25's k1 = 0.9!") == ["bm25", "s", "k1", "0", "9"]


def test_rrf_matches_hand_calculation():
    fused = rrf([ranked("a", "b"), ranked("b", "c")], k=60)
    assert [r.chunk_id for r in fused] == ["b", "a", "c"]
    assert [r.score for r in fused] == pytest.approx([1 / 62 + 1 / 61, 1 / 61, 1 / 62])


def test_rrf_weights_and_depth():
    fused = rrf([ranked("a"), ranked("b")], weights=[0.2, 1.0], depth=1)
    assert [r.chunk_id for r in fused] == ["b"]
    with pytest.raises(ValueError):
        rrf([ranked("a"), ranked("b")], weights=[1.0])


def test_bm25_search_and_reload(tmp_path):
    index = BM25Index.build(CHUNKS)
    results = index.search("How does BM25 work?")
    assert [r.chunk_id for r in results] == ["bm25"]
    assert index.search("zebra") == []

    index.save(tmp_path)
    assert BM25Index.load(tmp_path).search("How does BM25 work?") == results


def test_dense_search_and_reload(tmp_path):
    index = DenseIndex.build(CHUNKS, FakeEncoder())
    results = index.search("dense search", depth=2)
    assert results[0].chunk_id == "dense"
    assert len(results) == 2

    index.save(tmp_path)
    assert DenseIndex.load(tmp_path, FakeEncoder()).search("dense search", depth=2) == results


def test_dense_index_rejects_a_different_model(tmp_path):
    DenseIndex.build(CHUNKS, FakeEncoder("base")).save(tmp_path)
    with pytest.raises(ValueError, match="Rebuild"):
        DenseIndex.load(tmp_path, FakeEncoder("fine-tuned"))


def test_question_with_no_results_scores_zero():
    judgments = {"q1": {"a": 1}, "q2": {"b": 1}}
    scores = score(judgments, {"q1": ranked("a"), "q2": []})
    assert scores["recall@10"] == pytest.approx(0.5)
    assert scores["mrr@10"] == pytest.approx(0.5)
