"""Train the BM25-or-dense router on half of the questions and test it on the other half."""

import argparse
import json
import random
from pathlib import Path

import numpy as np
from ranx import Qrels, Run, evaluate

from rag.config import load_config
from rag.evaluation.retrieval import METRICS, score, significance
from rag.retrieval.bm25 import BM25Index
from rag.retrieval.dense import DenseIndex, SentenceEncoder
from rag.retrieval.fusion import rrf
from rag.retrieval.router import Router, features


def ndcg_per_question(qrels: dict, results: dict) -> dict[str, float]:
    run = Run({q: {r.chunk_id: r.score for r in results[q]} or {"__none__": 0.0} for q in qrels})
    evaluate(Qrels(qrels), run, "ndcg@10")
    return {q: float(v) for q, v in run.scores["ndcg@10"].items()}


def repeat_splits(rows: dict, bm25: dict, dense: dict, hybrid: dict, repeats: int = 20) -> dict:
    """Retrain on different random halves, to check that one split was not just lucky."""
    qids, routed, others = sorted(rows), [], {"dense": [], "hybrid": []}
    half = len(qids) // 2
    for seed in range(repeats):
        order = random.Random(seed).sample(qids, len(qids))
        train, test = order[:half], order[half:]
        router = Router().fit(
            [rows[q] for q in train], [bm25[q] for q in train], [dense[q] for q in train]
        )
        picks_dense = router.dense_probability([rows[q] for q in test]) >= 0.5
        routed.append(np.mean([dense[q] if p else bm25[q] for q, p in zip(test, picks_dense)]))
        others["dense"].append(np.mean([dense[q] for q in test]))
        others["hybrid"].append(np.mean([hybrid[q] for q in test]))
    return {
        "splits": repeats,
        "mean_router_ndcg@10": float(np.mean(routed)),
        "beats_dense": int(np.sum(np.array(routed) > others["dense"])),
        "beats_hybrid": int(np.sum(np.array(routed) > others["hybrid"])),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--indexes", type=Path, default=Path("indexes"))
    parser.add_argument("--model-out", type=Path, default=Path("models/router.joblib"))
    parser.add_argument("--out", type=Path, default=Path("results/router.json"))
    args = parser.parse_args()

    config = load_config(args.config)
    depth, seed = config["retrieval"]["depth"], config["seed"]
    queries, qrels = (
        json.loads((args.data / f"{name}.json").read_text(encoding="utf-8"))
        for name in ("queries", "qrels")
    )

    encoder = SentenceEncoder(
        config["dense"]["model"], config["dense"]["max_seq_length"], config["dense"]["batch_size"]
    )
    bm25_index = BM25Index.load(args.indexes / "bm25")
    dense_index = DenseIndex.load(args.indexes / "dense", encoder)
    bm25 = {q: bm25_index.search(text, depth) for q, text in queries.items()}
    dense = dict(zip(queries, dense_index.search_many(list(queries.values()), depth)))

    rows = {q: features(text, bm25[q], dense[q]) for q, text in queries.items()}
    bm25_ndcg, dense_ndcg = ndcg_per_question(qrels, bm25), ndcg_per_question(qrels, dense)

    qids = sorted(qrels)
    random.Random(seed).shuffle(qids)
    half = len(qids) // 2
    train, test = qids[:half], qids[half:]

    router = Router().fit(
        [rows[q] for q in train], [bm25_ndcg[q] for q in train], [dense_ndcg[q] for q in train]
    )
    picks_dense = dict(zip(test, router.dense_probability([rows[q] for q in test]) >= 0.5))

    judged = {q: qrels[q] for q in test}
    systems = {
        "BM25": {q: bm25[q] for q in test},
        "Dense": {q: dense[q] for q in test},
        "Router": {q: dense[q] if picks_dense[q] else bm25[q] for q in test},
        "Hybrid": {q: rrf([bm25[q], dense[q]], k=config["fusion"]["k"]) for q in test},
    }
    # The best any BM25-or-dense router could do: always pick the right one.
    perfect = {q: dense[q] if dense_ndcg[q] >= bm25_ndcg[q] else bm25[q] for q in test}

    scores = {name: score(judged, results) for name, results in systems.items()}
    scores["Perfect router"] = score(judged, perfect)
    differs = [q for q in test if bm25_ndcg[q] != dense_ndcg[q]]
    correct = np.mean([picks_dense[q] == (dense_ndcg[q] > bm25_ndcg[q]) for q in differs])
    always_dense = np.mean([dense_ndcg[q] > bm25_ndcg[q] for q in differs])
    report = str(significance(judged, systems, seed))

    print(f"train {len(train):,} | test {len(test):,} | systems differ on {len(differs):,}")
    print(f"{'system':16s}" + "".join(f"{m:>12s}" for m in METRICS))
    for name, values in scores.items():
        print(f"{name:16s}" + "".join(f"{values[m]:12.3f}" for m in METRICS))
    print(f"right choice when they differ: {correct:.1%} (always dense: {always_dense:.1%})")
    print(f"sent to dense: {np.mean(list(picks_dense.values())):.1%}")
    print(report)

    hybrid = {q: rrf([bm25[q], dense[q]], k=config["fusion"]["k"]) for q in qrels}
    repeated = repeat_splits(rows, bm25_ndcg, dense_ndcg, ndcg_per_question(qrels, hybrid))
    print(repeated)

    router.save(args.model_out)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    output = {
        "test_questions": len(test),
        "scores": scores,
        "right_choice_when_different": float(correct),
        "always_dense_right_choice": float(always_dense),
        "share_sent_to_dense": float(np.mean(list(picks_dense.values()))),
        "significance": report,
        "repeated_splits": repeated,
    }
    args.out.write_text(json.dumps(output, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
