"""Reciprocal Rank Fusion (RRF): merge ranked lists using positions, not raw scores."""

from collections.abc import Sequence

from rag.schema import SearchResult


def rrf(
    rankings: Sequence[Sequence[SearchResult]],
    k: int = 60,
    weights: Sequence[float] | None = None,
    depth: int = 100,
) -> list[SearchResult]:
    """Each list adds weight / (k + rank) to a chunk, where rank 1 is best.

    Equal weights give the version used in the report.
    """
    if weights is None:
        weights = [1.0] * len(rankings)
    if len(weights) != len(rankings):
        raise ValueError(f"Got {len(rankings)} rankings but {len(weights)} weights")

    points: dict[str, float] = {}
    for ranking, weight in zip(rankings, weights):
        for rank, result in enumerate(ranking, start=1):
            points[result.chunk_id] = points.get(result.chunk_id, 0.0) + weight / (k + rank)

    best = sorted(points, key=points.get, reverse=True)[:depth]
    return [SearchResult(chunk_id, points[chunk_id]) for chunk_id in best]
