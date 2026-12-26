"""Fine-tune the dense encoder on Natural Questions pairs. Needs a GPU for the full run."""

import argparse
import json
import re
from pathlib import Path

import torch
from datasets import load_dataset
from sentence_transformers import (
    SentenceTransformer,
    SentenceTransformerTrainer,
    SentenceTransformerTrainingArguments,
)
from sentence_transformers.evaluation import InformationRetrievalEvaluator
from sentence_transformers.losses import MultipleNegativesRankingLoss
from sentence_transformers.training_args import BatchSamplers

from rag.config import load_config


def normalise(text: str) -> str:
    """Lower-case, no punctuation, single spaces, so near-identical texts compare equal."""
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", text.lower())).strip()


def load_clean_pairs(data: Path):
    """Training pairs without repeated questions, test questions or test answers."""
    corpus, queries, qrels = (
        json.loads((data / f"{name}.json").read_text(encoding="utf-8"))
        for name in ("corpus", "queries", "qrels")
    )
    test_questions = {normalise(q) for q in queries.values()}
    test_answers = {
        normalise(corpus[d]["title"] + " " + corpus[d]["text"])
        for judged in qrels.values()
        for d in judged
    }
    pairs = load_dataset("sentence-transformers/natural-questions", split="train")

    seen, keep = set(), []
    removed = {"repeated question": 0, "test question": 0, "test answer": 0}
    for i, (question, answer) in enumerate(zip(pairs["query"], pairs["answer"])):
        key = normalise(question)
        if key in seen:
            removed["repeated question"] += 1
            continue
        seen.add(key)
        if key in test_questions:
            removed["test question"] += 1
        elif normalise(answer) in test_answers:
            removed["test answer"] += 1
        else:
            keep.append(i)
    print(f"{len(pairs):,} pairs, removed {removed}, kept {len(keep):,}")
    return pairs.select(keep)


def build_evaluator(pairs) -> InformationRetrievalEvaluator:
    """Questions that share a passage point to the same copy of it."""
    answer_ids: dict[str, str] = {}
    for answer in pairs["answer"]:
        answer_ids.setdefault(answer, f"d{len(answer_ids)}")
    return InformationRetrievalEvaluator(
        queries={f"q{i}": q for i, q in enumerate(pairs["query"])},
        corpus={doc_id: answer for answer, doc_id in answer_ids.items()},
        relevant_docs={f"q{i}": {answer_ids[a]} for i, a in enumerate(pairs["answer"])},
        name="nq-val",
        ndcg_at_k=[10],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("models/minilm-nq"))
    parser.add_argument("--train-size", type=int, default=20_000)
    parser.add_argument("--val-size", type=int, default=2_000)
    args = parser.parse_args()

    config = load_config(args.config)
    seed = config["seed"]
    split = load_clean_pairs(args.data).train_test_split(test_size=args.val_size, seed=seed)
    train = split["train"].shuffle(seed=seed).select(range(args.train_size))
    evaluator = build_evaluator(split["test"])

    model = SentenceTransformer(config["dense"]["model"])
    model.max_seq_length = config["dense"]["max_seq_length"]
    before = evaluator(model)["nq-val_cosine_ndcg@10"]

    trainer = SentenceTransformerTrainer(
        model=model,
        args=SentenceTransformerTrainingArguments(
            output_dir=str(args.out / "checkpoints"),
            num_train_epochs=1,
            per_device_train_batch_size=64,
            learning_rate=2e-5,
            warmup_ratio=0.1,
            fp16=torch.cuda.is_available(),
            batch_sampler=BatchSamplers.NO_DUPLICATES,
            logging_steps=25,
            save_strategy="no",
            seed=seed,
            report_to="none",
        ),
        train_dataset=train,
        loss=MultipleNegativesRankingLoss(model, scale=20.0),
    )
    trainer.train()

    after = evaluator(model)["nq-val_cosine_ndcg@10"]
    print(f"Validation nDCG@10: {before:.4f} -> {after:.4f}")
    model.save(str(args.out))


if __name__ == "__main__":
    main()
