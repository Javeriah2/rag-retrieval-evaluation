# Evaluating Retrieval Strategies for RAG

A RAG system can only answer well if it first finds the right passage. This project compares
keyword (BM25), dense and hybrid retrieval on 3,452 real questions, then fine-tunes the dense
model and asks: **does hybrid search still help once the dense retriever is strong?**

It covers the retrieval half of RAG. There is no answer generation here.

## Findings

1. **Fine-tuning gave the best ranking.** Dense nDCG@10 rose from 0.838 to 0.890.
2. **Hybrid search is not always better.** Equal-weight fusion with BM25 helped the original dense
   model (0.838 to 0.862) but hurt the fine-tuned one (0.890 to 0.874). BM25 gets an equal vote
   even when it is the weaker system, so it can push correct passages down.
3. **There is a trade-off.** The fine-tuned hybrid still had the highest recall, which matters if a
   reranker follows.

## Results

| System | nDCG@10 | Recall@10 | Recall@100 | MRR@10 |
|---|---|---|---|---|
| BM25 | 0.791 | 0.881 | 0.952 | 0.774 |
| Dense, zero-shot | 0.838 | 0.905 | 0.968 | 0.825 |
| Hybrid, zero-shot | 0.862 | 0.948 | 0.990 | 0.843 |
| **Dense, fine-tuned** | **0.890** | 0.953 | 0.988 | **0.875** |
| Hybrid, fine-tuned | 0.874 | **0.955** | **0.994** | 0.857 |

These are from the original study, run on a Kaggle T4 GPU. The nDCG@10 differences described above
are significant (paired randomisation test, 1,000 permutations, p < 0.05).

### Re-run with this code

The original notebook was later refactored into this package. The zero-shot systems were re-run on a
laptop CPU ([full output](results/scores.json)). The fine-tuned model has not been re-run yet.

| System | Original nDCG@10 | This code |
|---|---|---|
| BM25 | 0.791 | 0.801 |
| Dense, zero-shot | 0.838 | 0.838 |
| Hybrid, zero-shot | 0.862 | 0.866 |

BM25 changed because `rank_bm25` was replaced with `bm25s`, which weights common words slightly
differently. It was also about 28x faster on the same laptop (400 questions: 15.5 s to 0.5 s).

Tuning the BM25 weight on half of the questions and testing on the other half made no significant
difference for the zero-shot model (0.867, against 0.866 with equal weights).

## How it works

```
question ──┬─ BM25 (exact words) ───────┬─ Reciprocal Rank Fusion ─ top 100 ─ metrics
           └─ MiniLM embeddings (meaning) ┘
```

- **Data:** 15,000 passages from BEIR Natural Questions: all 4,201 that answer a question, plus
  random others.
- **Dense model:** `msmarco-MiniLM-L6-cos-v5`, with exact cosine search.
- **Fusion:** each list gives a passage `weight / (60 + rank)` points.
- **Fine-tuning:** 20,000 question-passage pairs with Multiple Negatives Ranking Loss. Repeated
  questions, test questions and pairs containing a test answer are removed first.

## Run it

Needs [uv](https://docs.astral.sh/uv/). The dataset download is about 475 MB.

```
uv sync
uv run python scripts/prepare_data.py
uv run python scripts/run_experiments.py
```

To include fine-tuning (use a GPU):

```
uv run python scripts/finetune.py
uv run python scripts/run_experiments.py --finetuned models/minilm-nq
```

Run the tests with `uv run pytest`.

## Limitations

- **Scores are higher than they would be on the full corpus.** The subset keeps every correct
  passage but only a small share of the 2.68M others, so search is easier. Compare systems with each
  other, not with published full-corpus scores.
- Training and test questions both come from Natural Questions, so gains may not carry over to other
  topics.
- Fine-tuning was run once, with one seed.

## Background

This began as university coursework: a partial replication of Abirami et al., "Evaluating lexical,
dense, and hybrid retrieval pipelines for RAG" (IEEE PuneCon 2025). Fine-tuning is my extension.
