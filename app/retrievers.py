"""Lexical (BM25Okapi) and dense vector retrievers."""

from __future__ import annotations

from collections import defaultdict
from typing import Protocol

import numpy as np

from app.index import SearchIndex, tokenize
from app.schemas import RetrievalHit


class Retriever(Protocol):
    name: str

    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievalHit]: ...


def _build_hits(
    index: SearchIndex,
    scored_indices: list[tuple[int, float]],
    retriever_name: str,
    top_k: int,
) -> list[RetrievalHit]:
    hits: list[RetrievalHit] = []
    for rank, (chunk_idx, score) in enumerate(scored_indices[:top_k], start=1):
        chunk = index.chunks[chunk_idx]
        hits.append(
            RetrievalHit(
                chunk_id=chunk.chunk_id,
                doc_id=chunk.doc_id,
                title=chunk.title,
                score=float(score),
                rank=rank,
                text=chunk.text,
                retriever=retriever_name,
            )
        )
    return hits


class BM25Retriever:
    """Hand-implemented BM25Okapi lexical retriever over precomputed inverted index."""

    name = "bm25"

    def __init__(self, index: SearchIndex, k1: float = 1.5, b: float = 0.75) -> None:
        if k1 < 0:
            raise ValueError("k1 must be non-negative")
        if not (0.0 <= b <= 1.0):
            raise ValueError("b must be in [0, 1]")
        self.index = index
        self.k1 = k1
        self.b = b

    def score_all(self, query: str) -> dict[int, float]:
        bm25 = self.index.bm25_index
        if not bm25.doc_lengths or bm25.avgdl == 0.0:
            return {}

        query_terms = tokenize(query)
        scores: dict[int, float] = defaultdict(float)

        for term in query_terms:
            postings = bm25.postings.get(term)
            if not postings:
                continue
            idf = bm25.idf[term]
            for doc_idx in postings:
                tf = bm25.doc_freqs[doc_idx][term]
                dl = bm25.doc_lengths[doc_idx]
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / bm25.avgdl))
                scores[doc_idx] += idf * ((tf * (self.k1 + 1.0)) / denom)

        return dict(scores)

    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievalHit]:
        score_map = self.score_all(query)
        ranked = sorted(
            score_map.items(),
            key=lambda item: (-item[1], self.index.chunks[item[0]].chunk_id),
        )
        # Pad with zero-score unseen chunks only if caller asks for more than matched
        if len(ranked) < top_k:
            seen = {idx for idx, _ in ranked}
            unseen = sorted(
                (i for i in range(len(self.index.chunks)) if i not in seen),
                key=lambda i: self.index.chunks[i].chunk_id,
            )
            ranked.extend((i, 0.0) for i in unseen[: top_k - len(ranked)])
        return _build_hits(self.index, ranked, self.name, top_k)


class VectorRetriever:
    """Cosine-similarity dense retriever over L2-normalized document embeddings."""

    name = "vector"

    def __init__(self, index: SearchIndex) -> None:
        self.index = index

    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievalHit]:
        if self.index.dense_matrix.shape[0] == 0:
            return []
        q_vec = self.index.dense_encoder.encode_query(query)
        q_norm = float(np.linalg.norm(q_vec))
        if q_norm > 0.0:
            q_vec = q_vec / q_norm
        sims = self.index.dense_matrix @ q_vec
        ranked = sorted(
            ((idx, float(sims[idx])) for idx in range(len(sims))),
            key=lambda item: (-item[1], self.index.chunks[item[0]].chunk_id),
        )
        return _build_hits(self.index, ranked, self.name, top_k)
