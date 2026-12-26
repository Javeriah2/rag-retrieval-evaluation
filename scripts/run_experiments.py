"""Compare BM25, dense and hybrid retrieval on the Natural Questions subset.

Pass --finetuned to also test a model trained with scripts/finetune.py.
"""

import argparse
import json
import random
import time
from pathlib import Path

from rag.config import load_config
from rag.evaluation.retrieval import METRICS, Results, score, significance
from rag.retrieval.bm25 import BM25Index
from rag.retrieval.dense import DenseIndex, SentenceEncoder
from rag.retrieval.fusion import rrf
from rag.schema import Chunk

BM25_WEIGHTS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]


def fuse(bm25: Results, dense: Results, k: int, bm25_weight: float, depth: int) -> Results:
    return {
        qid: rrf([bm25[qid], dense[qid]], k=k, weights=[bm25_weight, 1.0], depth=depth)
        for qid in bm25
    }


def tune_bm25_weight(qrels, bm25: Results, dense: Results, k: int, depth: int, seed: int) -> dict:
    """Choose the BM25 weight on half the questions, then report on the unseen half."""
    qids = sorted(qrels)
    random.Random(seed).shuffle(qids)
    half = len(qids) // 2
    tune, test = ({q: qrels[q] for q in part} for part in (qids[:half], qids[half:]))

    fused = {w: fuse(bm25, dense, k, w, depth) for w in BM25_WEIGHTS}
    best = max(BM25_WEIGHTS, key=lambda w: score(tune, fused[w])["ndcg@10"])
    systems = {"Dense": dense, "Equal weights": fused[1.0], "Tuned weights": fused[best]}
    return {
        "best_bm25_weight": best,
        "test_questions": len(test),
        "test_scores": {name: score(test, results) for name, results in systems.items()},
        "significance": str(significance(test, systems, seed)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--finetuned", help="folder of the fine-tuned model")
    parser.add_argument("--out", type=Path, default=Path("results/scores.json"))
    args = parser.parse_args()

    config = load_config(args.config)
    depth, k, seed = config["retrieval"]["depth"], config["fusion"]["k"], config["seed"]
    corpus, queries, qrels = (
        json.loads((args.data / f"{name}.json").read_text(encoding="utf-8"))
        for name in ("corpus", "queries", "qrels")
    )
    chunks = [Chunk(doc_id, doc["text"], title=doc["title"]) for doc_id, doc in corpus.items()]
    seconds = {}

    index = BM25Index.build(chunks, **config["bm25"])
    start = time.perf_counter()
    bm25 = {qid: index.search(text, depth) for qid, text in queries.items()}
    seconds["bm25_search"] = time.perf_counter() - start

    systems = {"BM25": bm25}
    tuning = {}
    models = {"zero-shot": config["dense"]["model"]}
    if args.finetuned:
        models["fine-tuned"] = args.finetuned
    for label, model in models.items():
        encoder = SentenceEncoder(
            model, config["dense"]["max_seq_length"], config["dense"]["batch_size"]
        )
        start = time.perf_counter()
        dense_index = DenseIndex.build(chunks, encoder)
        seconds[f"encode_passages_{label}"] = time.perf_counter() - start
        dense = dict(zip(queries, dense_index.search_many(list(queries.values()), depth)))
        systems[f"Dense {label}"] = dense
        systems[f"Hybrid {label}"] = fuse(bm25, dense, k, 1.0, depth)
        tuning[label] = tune_bm25_weight(qrels, bm25, dense, k, depth, seed)

    scores = {name: score(qrels, results) for name, results in systems.items()}
    print(f"{'system':20s}" + "".join(f"{m:>12s}" for m in METRICS))
    for name, values in scores.items():
        print(f"{name:20s}" + "".join(f"{values[m]:12.3f}" for m in METRICS))
    report = str(significance(qrels, systems, seed))
    print(report)
    for label, result in tuning.items():
        print(f"\nTuned fusion, {label}: BM25 weight {result['best_bm25_weight']}")
        print(result["significance"])

    args.out.parent.mkdir(parents=True, exist_ok=True)
    output = {
        "scores": scores,
        "significance": report,
        "weight_tuning": tuning,
        "seconds": seconds,
    }
    args.out.write_text(json.dumps(output, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
