"""Unit tests for Reciprocal Rank Fusion and Hybrid reranking."""

import math

from app.index import SearchIndex, load_corpus
from app.retrievers import (
    HybridRRFRetriever,
    HybridRerankRetriever,
    reciprocal_rank_fusion,
)


def test_rrf_formula_matches_hand_computation() -> None:
    # Toy rankings with k=60:
    # List A: [doc_a (r1), doc_b (r2), doc_c (r3)]
    # List B: [doc_b (r1), doc_d (r2), doc_a (r3)]
    list_a = ["doc_a", "doc_b", "doc_c"]
    list_b = ["doc_b", "doc_d", "doc_a"]
    fused = dict(reciprocal_rank_fusion([list_a, list_b], rrf_k=60))

    assert math.isclose(fused["doc_a"], 1 / 61 + 1 / 63, rel_tol=1e-12)
    assert math.isclose(fused["doc_b"], 1 / 62 + 1 / 61, rel_tol=1e-12)
    assert math.isclose(fused["doc_c"], 1 / 63, rel_tol=1e-12)
    assert math.isclose(fused["doc_d"], 1 / 62, rel_tol=1e-12)

    # doc_b should slightly beat doc_a: (1/61+1/62) > (1/61+1/63)
    ordered = [doc_id for doc_id, _ in reciprocal_rank_fusion([list_a, list_b], rrf_k=60)]
    assert ordered == ["doc_b", "doc_a", "doc_d", "doc_c"]


def test_rrf_deduplicates_within_single_list() -> None:
    fused = dict(reciprocal_rank_fusion([["x", "x", "y"]], rrf_k=10))
    assert math.isclose(fused["x"], 1 / 11, rel_tol=1e-12)
    assert math.isclose(fused["y"], 1 / 13, rel_tol=1e-12)


def test_hybrid_rrf_and_rerank_are_deterministic() -> None:
    docs = load_corpus("data/corpus.jsonl")
    index = SearchIndex.build(docs)

    rrf = HybridRRFRetriever(index, rrf_k=60, candidate_k=20)
    rerank = HybridRerankRetriever(index, rrf_k=60, candidate_k=20)

    q = "SQLSTATE 23505 duplicate insert conflict"
    h1 = rrf.retrieve(q, top_k=5)
    h2 = rrf.retrieve(q, top_k=5)
    assert [h.doc_id for h in h1] == [h.doc_id for h in h2]
    assert h1[0].doc_id == "sqlstate-23505-unique"

    r1 = rerank.retrieve(q, top_k=5)
    r2 = rerank.retrieve(q, top_k=5)
    assert [h.doc_id for h in r1] == [h.doc_id for h in r2]
    assert r1[0].doc_id == "sqlstate-23505-unique"
