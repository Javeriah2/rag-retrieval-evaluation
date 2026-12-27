"""Time the demo from start to finish on questions the router was not trained on."""

import argparse
import json
import random
import statistics
import sys
import time
from pathlib import Path

from gradio_client import Client

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import build_app
from rag.config import load_config
from rag.pipeline import Pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", type=int, default=10)
    parser.add_argument("--out", type=Path, default=Path("results/demo_latency.json"))
    args = parser.parse_args()

    config = load_config()
    queries = json.loads(Path("data/queries.json").read_text(encoding="utf-8"))
    qids = sorted(queries)
    random.Random(config["seed"]).shuffle(qids)  # same split as train_router.py
    chosen = qids[len(qids) // 2 :][: args.questions]

    app = build_app(Pipeline.load(config))
    _, url, _ = app.launch(prevent_thread_lock=True, quiet=True)
    client = Client(url, verbose=False)
    client.predict("warm up", "router", api_name="/ask")  # load the model before timing

    rows = []
    for qid in chosen:
        start = time.perf_counter()
        answer, route, timing, _ = client.predict(queries[qid], "router", api_name="/ask")
        seconds = time.perf_counter() - start
        rows.append(
            {
                "question": queries[qid],
                "answer": answer,
                "route": route,
                "timing": timing,
                "seconds": round(seconds, 1),
            }
        )
        print(f"{seconds:5.1f} s | {queries[qid]} | {route}\n        {answer}", flush=True)
    app.close()

    median = statistics.median(row["seconds"] for row in rows)
    print(f"median {median:.1f} s over {len(rows)} questions")
    output = {"model": config["generation"]["model"], "median_seconds": median, "answers": rows}
    args.out.write_text(json.dumps(output, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
