"""Build the 15,000-passage Natural Questions subset used in every experiment.

Keeps every passage that answers a test question, then adds random other passages.
The corpus is streamed from the zip, so the 2.68M passages never sit in memory.
"""

import argparse
import csv
import io
import json
import random
import urllib.request
import zipfile
from pathlib import Path

URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/nq.zip"


def read_jsonl(archive: zipfile.ZipFile, name: str):
    with archive.open(name) as file:
        for line in file:
            yield json.loads(line)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", type=Path, default=Path("data/nq.zip"))
    parser.add_argument("--out", type=Path, default=Path("data"))
    parser.add_argument("--size", type=int, default=15_000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    if not args.zip.exists():
        print("Downloading", URL)
        urllib.request.urlretrieve(URL, args.zip)

    with zipfile.ZipFile(args.zip) as archive:
        qrels: dict[str, dict[str, int]] = {}
        with archive.open("nq/qrels/test.tsv") as file:
            for row in csv.DictReader(io.TextIOWrapper(file, "utf-8"), delimiter="\t"):
                if int(row["score"]) > 0:
                    qrels.setdefault(row["query-id"], {})[row["corpus-id"]] = int(row["score"])
        relevant = {doc_id for judged in qrels.values() for doc_id in judged}

        # Sorted first, so the same seed always picks the same passages.
        others = sorted(
            row["_id"]
            for row in read_jsonl(archive, "nq/corpus.jsonl")
            if row["_id"] not in relevant
        )
        if len(relevant) > args.size:
            raise ValueError(f"{len(relevant)} relevant passages do not fit in {args.size}")
        chosen = relevant | set(random.Random(args.seed).sample(others, args.size - len(relevant)))

        corpus = {
            row["_id"]: {"title": row.get("title", ""), "text": row["text"]}
            for row in read_jsonl(archive, "nq/corpus.jsonl")
            if row["_id"] in chosen
        }
        queries = {
            row["_id"]: row["text"]
            for row in read_jsonl(archive, "nq/queries.jsonl")
            if row["_id"] in qrels
        }

    missing = relevant - corpus.keys()
    if missing or queries.keys() != qrels.keys():
        raise ValueError(f"Dataset is incomplete: {len(missing)} relevant passages missing")

    corpus = dict(sorted(corpus.items()))
    for name, data in [("corpus", corpus), ("queries", queries), ("qrels", qrels)]:
        (args.out / f"{name}.json").write_text(json.dumps(data), encoding="utf-8")
    print(f"{len(corpus):,} passages | {len(relevant):,} relevant | {len(queries):,} questions")


if __name__ == "__main__":
    main()
