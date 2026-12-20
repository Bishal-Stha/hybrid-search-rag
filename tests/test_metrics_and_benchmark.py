"""Unit tests for metrics, latency stats, grounded answerer, and benchmark smoke test."""

import math
from pathlib import Path

from app.answer import assemble_grounded_answer
from app.index import SearchIndex, load_corpus
from app.metrics import (
    aggregate_metrics,
    hit_rate_at_k,
    measure_latency_ms,
    reciprocal_rank,
    summarize_latency_ms,
)
from app.retrievers import HybridRRFRetriever
from benchmark.run import run_benchmark


def test_metrics_on_toy_rankings() -> None:
    retrieved = ["d1", "d2", "d3", "d4", "d5"]
    assert hit_rate_at_k(retrieved, ["d3"], k=1) == 0.0
    assert hit_rate_at_k(retrieved, ["d3"], k=3) == 1.0
    assert hit_rate_at_k(retrieved, ["d3"], k=5) == 1.0
    assert math.isclose(reciprocal_rank(retrieved, ["d3"]), 1.0 / 3.0, rel_tol=1e-12)
    assert reciprocal_rank(retrieved, ["missing"]) == 0.0

    # Multi-relevant picks the earliest rank
    assert math.isclose(reciprocal_rank(retrieved, ["d4", "d2"]), 0.5, rel_tol=1e-12)

    agg = aggregate_metrics(
        [
            {"hit_at_1": 1.0, "hit_at_3": 1.0, "hit_at_5": 1.0, "rr": 1.0},
            {"hit_at_1": 0.0, "hit_at_3": 1.0, "hit_at_5": 1.0, "rr": 0.5},
        ]
    )
    assert agg["n"] == 2
    assert math.isclose(agg["hit_at_1"], 0.5)
    assert math.isclose(agg["hit_at_3"], 1.0)
    assert math.isclose(agg["mrr"], 0.75)


def test_latency_stats_helper() -> None:
    stats = summarize_latency_ms([1.0, 2.0, 3.0, 4.0, 5.0])
    assert math.isclose(stats["mean_ms"], 3.0)
    assert math.isclose(stats["min_ms"], 1.0)
    assert math.isclose(stats["max_ms"], 5.0)
    assert stats["p95_ms"] >= 4.0
    assert stats["n"] == 5

    empty = summarize_latency_ms([])
    assert empty["n"] == 0 and empty["mean_ms"] == 0.0

    measured = measure_latency_ms(lambda q: q.lower(), ["a", "b"], warmup=2, repeats=2)
    assert measured["n"] == 4
    assert measured["mean_ms"] >= 0.0


def test_grounded_answer_includes_citations() -> None:
    docs = load_corpus("data/corpus.jsonl")
    index = SearchIndex.build(docs)
    retriever = HybridRRFRetriever(index)
    hits = retriever.retrieve("HTTP 429 Retry-After backoff", top_k=3)
    res = assemble_grounded_answer("HTTP 429 Retry-After backoff", hits, max_sentences=2)
    assert "[http-429-rate-limit]" in str(res["answer"])
    assert any(c["doc_id"] == "http-429-rate-limit" for c in res["citations"])


def test_end_to_end_benchmark_smoke(tmp_path: Path) -> None:
    payload = run_benchmark(
        corpus_path="data/corpus.jsonl",
        questions_path="data/questions.jsonl",
        output_dir=tmp_path,
        warmup=1,
        repeats=1,
    )
    assert (tmp_path / "benchmark.json").exists()
    assert (tmp_path / "benchmark.txt").exists()
    assert set(payload["results"].keys()) == {"bm25", "vector", "hybrid_rrf", "hybrid_rerank"}
    for name, res in payload["results"].items():
        assert res["overall"]["n"] == 40, name
        assert 0.0 <= res["overall"]["mrr"] <= 1.0
        assert set(res["by_query_type"].keys()) == {
            "exact_term",
            "paraphrase",
            "multi_hop",
            "mixed",
        }
