"""Per-query router: predicts whether BM25 or dense search ranks better for a question.

It looks at both result lists before choosing, so it aims for better rankings, not less work.
"""

from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from rag.retrieval.bm25 import tokenize
from rag.schema import SearchResult

FEATURES = [
    "query_words",
    "query_has_number",
    "bm25_top_score_per_word",
    "bm25_lead",
    "dense_top_score",
    "dense_lead",
    "shared_in_top_10",
    "same_top_result",
]


def _lead(results: list[SearchResult]) -> float:
    """How far the top result is ahead of the 10th, as a share of the top score."""
    if not results or results[0].score <= 0:
        return 0.0
    return (results[0].score - results[:10][-1].score) / results[0].score


def features(query: str, bm25: list[SearchResult], dense: list[SearchResult]) -> list[float]:
    words = tokenize(query)
    bm25_ids = [r.chunk_id for r in bm25[:10]]
    dense_ids = [r.chunk_id for r in dense[:10]]
    return [
        len(words),
        float(any(ch.isdigit() for ch in query)),
        bm25[0].score / max(len(words), 1) if bm25 else 0.0,
        _lead(bm25),
        dense[0].score if dense else 0.0,
        _lead(dense),
        len(set(bm25_ids) & set(dense_ids)),
        float(bool(bm25_ids) and bm25_ids[:1] == dense_ids[:1]),
    ]


class Router:
    def __init__(self, model=None):
        self._model = model or make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))

    def fit(self, rows: list[list[float]], bm25_ndcg, dense_ndcg) -> "Router":
        """Learn from questions where the two systems differ; bigger differences count more."""
        gap = np.asarray(dense_ndcg) - np.asarray(bm25_ndcg)
        differs = gap != 0
        self._model.fit(
            np.asarray(rows)[differs],
            gap[differs] > 0,
            logisticregression__sample_weight=np.abs(gap[differs]),
        )
        return self

    def dense_probability(self, rows: list[list[float]]) -> np.ndarray:
        return self._model.predict_proba(np.asarray(rows))[:, 1]

    def choose(self, query: str, bm25: list[SearchResult], dense: list[SearchResult]) -> str:
        probability = self.dense_probability([features(query, bm25, dense)])[0]
        return "dense" if probability >= 0.5 else "bm25"

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self._model, path)

    @classmethod
    def load(cls, path: str | Path) -> "Router":
        """Only load files you created: joblib files can run code when opened."""
        return cls(joblib.load(path))
