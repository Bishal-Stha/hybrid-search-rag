# hybrid-search-rag

A compact, reproducible benchmark comparing pure lexical search (BM25Okapi), dense vector search, Reciprocal Rank Fusion (RRF), and lightweight reranking over a frozen technical documentation corpus.

## Goals

- Show clearly where exact-term matching (error codes, flags, identifiers) favors BM25 and where paraphrased queries favor dense vectors.
- Fuse both ranked lists with hand-implemented Reciprocal Rank Fusion (`score(d) = sum(1 / (k + rank_i(d)))`).
- Measure Hit Rate@1/3/5, MRR, and latency head-to-head on identical frozen chunks and questions.
- Run fast and deterministically with zero large downloads (local LSA/SVD dense vectors by default, optional SentenceTransformers / CrossEncoder pluggable hooks).

## Status

Repository scaffold initialized. Corpus, retrievers, benchmark runner, and tests coming next.
