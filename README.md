# hybrid-search-rag

A compact, reproducible benchmark comparing pure lexical search (BM25Okapi), dense vector search, Reciprocal Rank Fusion (RRF), and lightweight reranking over a frozen technical documentation corpus.

## Dataset & Index (`app/index.py`)

- `data/corpus.jsonl`: 34 self-authored technical docs (`source: "self-authored-sample-corpus"`) covering HTTP/API errors, PostgreSQL internals, Kubernetes, networking, TLS, auth/security, Redis, storage, IaC, and observability. Includes exact codes and flags such as `HTTP 429`, `ERR_TIMED_OUT`, `pg_stat_activity`, `SQLSTATE 23505`, `OOMKilled`, `DEADLINE_EXCEEDED`, `EADDRINUSE`, and `JWT`.
- `data/questions.jsonl`: 40 labeled queries split across four types:
  - `exact_term` (14): rare codes, SQL views, flags, and identifiers
  - `paraphrase` (14): natural synonym/concept rephrasings avoiding exact doc keywords
  - `multi_hop` (6): questions spanning two documents/concepts
  - `mixed` (6): exact identifiers combined with natural language
- **Dual Index**: builds both a BM25 inverted index (with a code-preserving tokenizer that keeps underscores, hyphens, and dotted names intact) and L2-normalized dense embeddings via local `TruncatedSVD` over word + char TF-IDF. An optional `SentenceTransformerDenseEncoder` hook is included for swapping in neural embeddings without changing the retrieval interface.

## Status

Corpus, typed questions, Pydantic schemas, and dual index builder complete. Retrievers and tests coming next.
