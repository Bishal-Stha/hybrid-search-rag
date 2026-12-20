"""Lexical (BM25Okapi), dense vector, RRF hybrid, and reranking retrievers."""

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


def reciprocal_rank_fusion(
    ranked_lists: list[list[str]],
    rrf_k: int = 60,
) -> list[tuple[str, float]]:
    """Fuse multiple ranked ID lists using Reciprocal Rank Fusion.

    Formula:
        score(d) = sum_{i} 1 / (rrf_k + rank_i(d))
    where rank_i(d) is the 1-based position of document d in list i.
    Ties are broken deterministically by ID ascending.
    """
    if rrf_k < 0:
        raise ValueError("rrf_k must be non-negative")

    fused: dict[str, float] = defaultdict(float)
    for ranking in ranked_lists:
        seen_in_list: set[str] = set()
        for rank, item_id in enumerate(ranking, start=1):
            if item_id in seen_in_list:
                continue
            seen_in_list.add(item_id)
            fused[item_id] += 1.0 / (rrf_k + rank)

    return sorted(fused.items(), key=lambda item: (-item[1], item[0]))


class HybridRRFRetriever:
    """Hybrid retriever fusing BM25 and dense vector rankings via RRF."""

    name = "hybrid_rrf"

    def __init__(
        self,
        index: SearchIndex,
        rrf_k: int = 60,
        candidate_k: int = 20,
        bm25_k1: float = 1.5,
        bm25_b: float = 0.75,
    ) -> None:
        self.index = index
        self.rrf_k = rrf_k
        self.candidate_k = candidate_k
        self.bm25 = BM25Retriever(index, k1=bm25_k1, b=bm25_b)
        self.vector = VectorRetriever(index)
        self._chunk_idx_by_id = {c.chunk_id: i for i, c in enumerate(index.chunks)}

    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievalHit]:
        pool_size = max(top_k, self.candidate_k)
        # Only pass positive-scoring BM25 matches so unrelated docs do not gain rank credit
        bm25_scores = self.bm25.score_all(query)
        bm25_ranked_ids = [
            self.index.chunks[idx].chunk_id
            for idx, _ in sorted(
                ((i, s) for i, s in bm25_scores.items() if s > 0.0),
                key=lambda item: (-item[1], self.index.chunks[item[0]].chunk_id),
            )[:pool_size]
        ]

        vector_hits = self.vector.retrieve(query, top_k=pool_size)
        vector_ranked_ids = [h.chunk_id for h in vector_hits]

        fused = reciprocal_rank_fusion([bm25_ranked_ids, vector_ranked_ids], rrf_k=self.rrf_k)
        scored_indices = [(self._chunk_idx_by_id[cid], score) for cid, score in fused]
        return _build_hits(self.index, scored_indices, self.name, top_k)


class Reranker(Protocol):
    backend_name: str

    def score_pairs(self, query: str, candidates: list[RetrievalHit]) -> list[float]: ...


def _char_ngrams(text: str, n: int = 4) -> set[str]:
    clean = " ".join(text.lower().split())
    if len(clean) < n:
        return {clean} if clean else set()
    return {clean[i : i + n] for i in range(len(clean) - n + 1)}


def _is_code_token(token: str) -> bool:
    return any(ch in token for ch in "_-.") or any(ch.isdigit() for ch in token)


class LocalOverlapReranker:
    """Lightweight deterministic lexical + character + RRF-prior cross-scorer.

    Combines:
    - Token coverage (fraction of query tokens present in candidate)
    - Identifier/code token coverage (boosts exact codes, flags, and error names)
    - Title token match ratio
    - Character 4-gram containment (handles light morphological variation)
    - Normalized first-stage RRF prior
    """

    backend_name = "local_overlap"

    def score_pairs(self, query: str, candidates: list[RetrievalHit]) -> list[float]:
        if not candidates:
            return []

        q_tokens = set(tokenize(query))
        q_codes = {t for t in q_tokens if _is_code_token(t)}
        q_ngrams = _char_ngrams(query, n=4)
        max_rrf = max(c.score for c in candidates) or 1.0

        scores: list[float] = []
        for cand in candidates:
            doc_tokens = set(tokenize(cand.text))
            title_tokens = set(tokenize(cand.title))
            d_ngrams = _char_ngrams(cand.text, n=4)

            token_cov = (len(q_tokens & doc_tokens) / len(q_tokens)) if q_tokens else 0.0
            title_cov = (len(q_tokens & title_tokens) / len(q_tokens)) if q_tokens else 0.0
            code_cov = (len(q_codes & doc_tokens) / len(q_codes)) if q_codes else token_cov
            char_cov = (len(q_ngrams & d_ngrams) / len(q_ngrams)) if q_ngrams else 0.0
            rrf_prior = cand.score / max_rrf

            combined = (
                0.35 * rrf_prior
                + 0.25 * token_cov
                + 0.20 * code_cov
                + 0.12 * title_cov
                + 0.08 * char_cov
            )
            scores.append(float(combined))
        return scores


class CrossEncoderReranker:
    """Optional pluggable SentenceTransformers CrossEncoder reranker."""

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2") -> None:
        self.model_name = model_name
        self.backend_name = f"cross_encoder:{model_name}"
        try:
            from sentence_transformers import CrossEncoder  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "Optional backend 'sentence-transformers' is not installed. "
                "Install it with `pip install sentence-transformers` or use RERANK_BACKEND=local_overlap."
            ) from exc
        self._model = CrossEncoder(model_name)

    def score_pairs(self, query: str, candidates: list[RetrievalHit]) -> list[float]:
        if not candidates:
            return []
        pairs = [(query, f"{c.title}\n{c.text}") for c in candidates]
        raw = self._model.predict(pairs)
        return [float(s) for s in raw]


class HybridRerankRetriever:
    """Two-stage retriever: Hybrid RRF top-N candidates reranked to top-K."""

    name = "hybrid_rerank"

    def __init__(
        self,
        index: SearchIndex,
        rrf_k: int = 60,
        candidate_k: int = 20,
        bm25_k1: float = 1.5,
        bm25_b: float = 0.75,
        reranker: Reranker | None = None,
    ) -> None:
        self.index = index
        self.candidate_k = candidate_k
        self.hybrid = HybridRRFRetriever(
            index,
            rrf_k=rrf_k,
            candidate_k=candidate_k,
            bm25_k1=bm25_k1,
            bm25_b=bm25_b,
        )
        self.reranker: Reranker = reranker or LocalOverlapReranker()
        self._chunk_idx_by_id = {c.chunk_id: i for i, c in enumerate(index.chunks)}

    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievalHit]:
        candidates = self.hybrid.retrieve(query, top_k=max(top_k, self.candidate_k))
        rerank_scores = self.reranker.score_pairs(query, candidates)
        paired = sorted(
            (
                (self._chunk_idx_by_id[cand.chunk_id], float(score))
                for cand, score in zip(candidates, rerank_scores)
            ),
            key=lambda item: (-item[1], self.index.chunks[item[0]].chunk_id),
        )
        return _build_hits(self.index, paired, self.name, top_k)
