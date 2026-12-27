"""Build the BM25 and dense indexes once and save them, for the router and the demo."""

import argparse
import json
from pathlib import Path

from rag.config import load_config
from rag.retrieval.bm25 import BM25Index
from rag.retrieval.dense import DenseIndex, SentenceEncoder
from rag.schema import Chunk


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("indexes"))
    args = parser.parse_args()

    config = load_config(args.config)
    corpus = json.loads((args.data / "corpus.json").read_text(encoding="utf-8"))
    chunks = [Chunk(doc_id, doc["text"], title=doc["title"]) for doc_id, doc in corpus.items()]

    BM25Index.build(chunks, **config["bm25"]).save(args.out / "bm25")
    encoder = SentenceEncoder(
        config["dense"]["model"], config["dense"]["max_seq_length"], config["dense"]["batch_size"]
    )
    DenseIndex.build(chunks, encoder).save(args.out / "dense")
    print(f"Indexed {len(chunks):,} passages in {args.out}")


if __name__ == "__main__":
    main()
