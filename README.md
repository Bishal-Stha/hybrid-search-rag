# hybrid-search-rag

A compact, reproducible benchmark comparing pure lexical search (BM25Okapi), dense vector search, Reciprocal Rank Fusion (RRF), and lightweight reranking over a frozen technical documentation corpus.

## Architecture

- **Corpus & Questions**: 34 self-authored technical docs (`data/corpus.jsonl`) and 40 labeled queries (`data/questions.jsonl`) across `exact_term` (14), `paraphrase` (14), `multi_hop` (6), and `mixed` (6).
- **Dual Index (`app/index.py`)**: code-preserving tokenizer (`ERR_TIMED_OUT`, `http-429`, `pg_stat_activity`, `hmac.compare_digest` stay intact) + BM25 inverted index + L2-normalized local LSA/SVD dense vectors (optional `SentenceTransformerDenseEncoder` pluggable hook).
- **Retrievers (`app/retrievers.py`)**:
  - `BM25Retriever`: hand-implemented BM25Okapi with configurable `k1` and `b`.
  - `VectorRetriever`: cosine similarity over dense vectors with deterministic tie-breaking.

## Status

BM25 and dense vector retrievers implemented with unit tests passing. RRF fusion and reranker coming next.
