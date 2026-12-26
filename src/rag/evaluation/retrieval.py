"""Retrieval metrics and significance tests, as used in the report."""

from ranx import Qrels, Run, compare, evaluate

from rag.schema import SearchResult

METRICS = ["ndcg@10", "recall@10", "recall@100", "mrr@10"]

# question id -> relevant chunk id -> relevance
Judgments = dict[str, dict[str, int]]
# question id -> ranked results
Results = dict[str, list[SearchResult]]


def _to_run(results: Results, judgments: Judgments, name: str | None = None) -> Run:
    # Every judged question must be present, so one with no results scores 0
    # instead of being skipped. The placeholder id matches no real chunk.
    run = {
        qid: {r.chunk_id: r.score for r in results.get(qid, [])} or {"__no_results__": 0.0}
        for qid in judgments
    }
    return Run(run, name=name)


def score(judgments: Judgments, results: Results) -> dict[str, float]:
    values = evaluate(Qrels(judgments), _to_run(results, judgments), METRICS)
    return {name: float(value) for name, value in values.items()}


def significance(judgments: Judgments, systems: dict[str, Results], seed: int = 42):
    """Paired randomisation test on nDCG@10 (1,000 shuffles, p < 0.05)."""
    runs = [_to_run(results, judgments, name) for name, results in systems.items()]
    return compare(
        Qrels(judgments),
        runs,
        metrics=["ndcg@10"],
        stat_test="fisher",
        n_permutations=1000,
        max_p=0.05,
        random_seed=seed,
    )
