# hybrid-search-rag

A compact, reproducible benchmark comparing pure lexical search (BM25Okapi), dense vector search, Reciprocal Rank Fusion (RRF), and lightweight reranking over a frozen technical documentation corpus.

## Quickstart

```bash
python -m pip install -r requirements.txt
pytest
python -m benchmark.run
```

## Components

- `data/corpus.jsonl`: 34 self-authored technical docs (`source: "self-authored-sample-corpus"`).
- `data/questions.jsonl`: 40 labeled queries across `exact_term` (14), `paraphrase` (14), `multi_hop` (6), and `mixed` (6).
- `app/index.py`: code-preserving tokenizer, BM25 inverted index, and L2-normalized local LSA/SVD dense vectors (optional `SentenceTransformerDenseEncoder` hook).
- `app/retrievers.py`: `BM25Retriever`, `VectorRetriever`, `HybridRRFRetriever` (`score(d) = sum(1 / (k + rank_i(d)))`, default `k=60`), and `HybridRerankRetriever` (optional `CrossEncoderReranker` hook).
- `app/metrics.py`: Hit Rate@1/3/5, MRR, and warmup + mean/p95 ms latency helpers.
- `app/answer.py`: extractive grounded answer assembly with `[doc_id]` citations.
- `benchmark/run.py`: head-to-head comparison saving `results/benchmark.json` and `results/benchmark.txt`.

## Status

All core modules, unit tests, benchmark runner, and CI workflow are in place. Next: run the benchmark and publish results.
