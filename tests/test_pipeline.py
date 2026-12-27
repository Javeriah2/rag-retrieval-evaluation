import pytest

from rag import pipeline as pipeline_module
from rag.generation import NO_ANSWER, build_prompt, check_citations, generate
from rag.pipeline import Pipeline
from rag.retrieval.router import FEATURES, Router, features
from rag.schema import Chunk, SearchResult

CONFIG = {
    "retrieval": {"depth": 10},
    "fusion": {"k": 60},
    "generation": {"model": "fake", "passages": 1},
}
CHUNKS = {"a": Chunk("a", "Alpha text", title="A"), "b": Chunk("b", "Beta text", title="B")}


class FixedSearch:
    def __init__(self, chunk_id):
        self.results = [SearchResult(chunk_id, 1.0)]
        self.calls = 0

    def search(self, query, depth):
        self.calls += 1
        return self.results


class FixedRouter:
    def choose(self, query, bm25, dense):
        return "dense"


def make_pipeline():
    return Pipeline(FixedSearch("a"), FixedSearch("b"), FixedRouter(), CHUNKS, CONFIG)


def test_features_handle_empty_results():
    row = features("Who won in 1998?", [], [])
    assert len(row) == len(FEATURES)
    assert row[:2] == [4, 1.0]


def test_router_learns_and_reloads(tmp_path):
    strong, weak = [SearchResult("a", 0.9)], [SearchResult("b", 0.1)]
    dense_wins, bm25_wins = features("one two", weak, strong), features("one two", strong, weak)
    # The last row is a tie, so it should be ignored.
    router = Router().fit([dense_wins, bm25_wins, bm25_wins], [0, 1, 1], [1, 0, 1])
    assert router.choose("one two", weak, strong) == "dense"
    assert router.choose("one two", strong, weak) == "bm25"

    router.save(tmp_path / "router.joblib")
    assert Router.load(tmp_path / "router.joblib").choose("one two", strong, weak) == "bm25"


def test_citations_must_match_a_passage():
    answer = check_citations("Yes [1]. Also [2, 7]. In [2019] too.", passage_count=3)
    assert answer.cited == [1, 2]
    assert answer.invalid == [7, 2019]


def test_prompt_numbers_passages():
    prompt = build_prompt("Why?", list(CHUNKS.values()))
    assert "[1] A\nAlpha text" in prompt
    assert "[2] B\nBeta text" in prompt


def test_no_passages_means_no_model_call():
    assert generate("Why?", [], model="unused", url="http://invalid").text == NO_ANSWER


def test_pipeline_uses_the_routers_choice(monkeypatch):
    monkeypatch.setattr(pipeline_module, "generate", lambda q, chunks, m: check_citations("[1]", 1))
    response = make_pipeline().ask("Why?")
    assert response.retrieved.method == "dense"
    assert response.retrieved.chunks == [CHUNKS["b"]]
    assert response.answer.cited == [1]


def test_bm25_only_skips_dense_search():
    pipeline = make_pipeline()
    assert pipeline.retrieve("Why?", "bm25").chunks == [CHUNKS["a"]]
    assert pipeline._dense.calls == 0
    with pytest.raises(ValueError):
        pipeline.retrieve("Why?", "magic")
