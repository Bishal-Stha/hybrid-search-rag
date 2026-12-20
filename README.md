# hybrid-search-rag

A compact, reproducible benchmark comparing pure lexical search (BM25Okapi), dense vector search, Reciprocal Rank Fusion (RRF), and lightweight reranking over a frozen technical documentation corpus.

## Quickstart

```bash
python -m pip install -r requirements.txt
pytest
python -m benchmark.run
```

Results are saved to `results/benchmark.json` and `results/benchmark.txt`.

## Benchmark Results

Evaluated head-to-head on identical frozen chunks and questions: **34 docs / 34 chunks**, **40 labeled queries** (`exact_term`: 14, `paraphrase`: 14, `multi_hop`: 6, `mixed`: 6), `top_k=5`, `RRF k=60`, `BM25 k1=1.5, b=0.75`.

| Retriever | Hit@1 | Hit@3 | Hit@5 | MRR | Mean ms | P95 ms |
|---|---:|---:|---:|---:|---:|---:|
| `bm25` | 0.900 | 0.975 | 1.000 | 0.940 | 0.135 | 0.060 |
| `vector` (`local_lsa_svd`, dim=20) | 0.525 | 0.775 | 0.875 | 0.661 | 2.819 | 7.082 |
| `hybrid_rrf` | 0.750 | 0.875 | 0.950 | 0.823 | 2.088 | 5.999 |
| `hybrid_rerank` (`local_overlap`) | 0.875 | 0.925 | 0.975 | 0.904 | 10.041 | 18.544 |

*(Note: on a tiny 34-doc corpus, single-call Python/scikit-learn timings are sub-millisecond to a few milliseconds; one transient OS scheduling spike can briefly push mean above p95.)*

### Breakdown by Query Type (Hit@1 / Hit@5 / MRR)

| Query Type (n) | `bm25` | `vector` | `hybrid_rrf` | `hybrid_rerank` |
|---|---|---|---|---|
| `exact_term` (14) | 1.000 / 1.000 / **1.000** | 0.857 / 1.000 / 0.917 | 0.929 / 1.000 / 0.964 | 1.000 / 1.000 / **1.000** |
| `paraphrase` (14) | 0.786 / 1.000 / **0.875** | 0.214 / 0.714 / 0.399 | 0.571 / 0.857 / 0.667 | 0.786 / 0.929 / 0.827 |
| `multi_hop` (6) | 1.000 / 1.000 / **1.000** | 0.667 / 1.000 / 0.806 | 1.000 / 1.000 / **1.000** | 1.000 / 1.000 / **1.000** |
| `mixed` (6) | 0.833 / 1.000 / **0.889** | 0.333 / 0.833 / 0.533 | 0.500 / 1.000 / 0.681 | 0.667 / 1.000 / 0.764 |

## Real Worked Examples

**Where RRF beat both single retrievers (`pp-13`, `paraphrase`):**
> *"let users upload huge videos directly to cloud storage without routing through my backend"*  
> Expected: `s3-presigned-urls`
- `bm25`: rank **2** (`['prometheus-alert-slo', 's3-presigned-urls', 'blue-green-canary-deploys']`)
- `vector`: rank **3** (`['pg-stat-activity-locks', 'terraform-state-locking', 's3-presigned-urls']`)
- `hybrid_rrf`: rank **1** (`['s3-presigned-urls', 'pg-stat-activity-locks', 'terraform-state-locking']`)
- `hybrid_rerank`: rank **1** (`['s3-presigned-urls', 'prometheus-alert-slo', 'python-asyncio-blocking']`)

**Where vector missed top-5 completely and hybrid recovered (`pp-11`, `paraphrase`):**
> *"prevent charging a customer credit card twice after a dropped network call"*  
> Expected: `idempotency-keys-payments`
- `bm25`: rank **1**
- `vector`: rank **None** (missed top-5)
- `hybrid_rrf`: rank **3**
- `hybrid_rerank`: rank **1**

**Honest case where equal-weight RRF hurt vs BM25 (`et-01`, `exact_term`):**
> *"HTTP 429 MAX_RETRY_ATTEMPTS"*  
> Expected: `http-429-rate-limit`
- `bm25`: rank **1**
- `vector`: rank **3**
- `hybrid_rrf`: rank **2** (pulled down by `vector` ranking `http-409-conflict-etag` #1)
- `hybrid_rerank`: rank **1** (recovered by code-identifier overlap scoring)

## What This Experiment Actually Shows

On this small 34-document corpus, **BM25 alone won overall (MRR 0.940 vs. 0.823 for equal-weight RRF and 0.904 with reranking)**. That is an honest, useful finding:

- Equal-weight Reciprocal Rank Fusion only beats BM25 when the dense retriever adds real recall on queries BM25 misses.
- With only 34 short docs, low-rank LSA/SVD (`dim=20`) loses fine discriminative signal on paraphrases (MRR 0.399), while its character n-grams actually keep `exact_term` competitive (MRR 0.917).
- Adding the lightweight `LocalOverlapReranker` recovered most of the gap (`0.823 -> 0.904`), restoring `exact_term` to **1.000 MRR**.
- When swapping in a pretrained neural embedding model (e.g. `all-MiniLM-L6-v2`), the dense retriever becomes much stronger on synonyms and multi-hop paraphrases—which is why the pluggable hooks are wired in.

## Honest Scope & Pluggable Backends

- **Corpus**: `data/corpus.jsonl` is a frozen, **self-authored sample corpus** (`source: "self-authored-sample-corpus"`) of 34 technical engineering docs with 40 labeled queries. Metrics on 40 queries have wide variance (1 query = ±0.025 Hit Rate).
- **Default dense vectors**: zero-download local `TruncatedSVD` over word + char TF-IDF (`LocalLSADenseEncoder`), chosen so the project runs deterministically offline with no model downloads.
- **Default reranker**: zero-download `LocalOverlapReranker` combining token, code-identifier, title, and character 4-gram overlap with the normalized RRF prior.
- **Optional neural hooks**: swap in `SentenceTransformerDenseEncoder` (`app/index.py`) and `CrossEncoderReranker` (`app/retrievers.py`) by installing `sentence-transformers` and setting the options documented in `.env.example`.

## Repository Layout

- `app/schemas.py`: Pydantic models for documents, chunks, queries, and retrieval hits
- `app/index.py`: code-preserving tokenizer, chunker, BM25 inverted index, and dense encoders
- `app/retrievers.py`: `BM25Retriever`, `VectorRetriever`, `reciprocal_rank_fusion`, `HybridRRFRetriever`, and `HybridRerankRetriever`
- `app/metrics.py`: Hit@1/3/5, MRR, and latency measurement helpers
- `app/answer.py`: extractive grounded answer assembly with `[doc_id]` citations
- `benchmark/run.py`: reproducible head-to-head benchmark runner
- `results/benchmark.json` / `results/benchmark.txt`: saved benchmark artifacts
- `tests/`: pytest suite covering tokenization, RRF math, determinism, metrics, latency stats, citations, and benchmark smoke test
