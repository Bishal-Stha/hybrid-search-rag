# hybrid-search-rag

A compact, reproducible benchmark comparing pure lexical search (BM25Okapi), dense vector search, Reciprocal Rank Fusion (RRF), and lightweight reranking over a frozen technical documentation corpus.

## Architecture

- **Corpus & Questions**: 34 self-authored technical docs (`data/corpus.jsonl`) and 40 labeled queries (`data/questions.jsonl`) across `exact_term` (14), `paraphrase` (14), `multi_hop` (6), and `mixed` (6).
- **Dual Index (`app/index.py`)**: code-preserving tokenizer (`ERR_TIMED_OUT`, `http-429`, `pg_stat_activity`, `hmac.compare_digest` stay intact) + BM25 inverted index + L2-normalized local LSA/SVD dense vectors (optional `SentenceTransformerDenseEncoder` pluggable hook).
- **Retrievers (`app/retrievers.py`)**:
  - `BM25Retriever`: hand-implemented BM25Okapi (`k1=1.5`, `b=0.75`).
  - `VectorRetriever`: cosine similarity over dense vectors.
  - `HybridRRFRetriever`: hand-implemented Reciprocal Rank Fusion (`score(d) = sum(1 / (k + rank_i(d)))`, default `k=60`), fusing positive-scoring BM25 matches with dense candidates.
  - `HybridRerankRetriever`: reranks RRF top-20 -> top-5 with `LocalOverlapReranker` (token, code-identifier, title, char 4-gram overlap + RRF prior). Optional `CrossEncoderReranker` pluggable hook included.

## Status

All four retrievers and RRF/reranker unit tests are implemented. Metrics, grounded answer assembly, benchmark runner, and CI workflow coming next.
