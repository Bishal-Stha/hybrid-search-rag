"""Retrieval quality metrics and latency measurement helpers."""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable, Sequence
from typing import Any

import numpy as np


def hit_rate_at_k(
    retrieved_doc_ids: Sequence[str],
    relevant_doc_ids: Iterable[str],
    k: int,
) -> float:
    """Return 1.0 if any relevant doc appears within the top-k retrieved IDs, else 0.0."""
    if k <= 0:
        raise ValueError("k must be positive")
    relevant = set(relevant_doc_ids)
    if not relevant:
        return 0.0
    return 1.0 if any(doc_id in relevant for doc_id in retrieved_doc_ids[:k]) else 0.0


def reciprocal_rank(
    retrieved_doc_ids: Sequence[str],
    relevant_doc_ids: Iterable[str],
) -> float:
    """Return 1 / rank of the first relevant document (1-based), or 0.0 if absent."""
    relevant = set(relevant_doc_ids)
    if not relevant:
        return 0.0
    for rank, doc_id in enumerate(retrieved_doc_ids, start=1):
        if doc_id in relevant:
            return 1.0 / rank
    return 0.0


def first_relevant_rank(
    retrieved_doc_ids: Sequence[str],
    relevant_doc_ids: Iterable[str],
) -> int | None:
    """Return the 1-based rank of the first relevant doc, or None if not found."""
    relevant = set(relevant_doc_ids)
    for rank, doc_id in enumerate(retrieved_doc_ids, start=1):
        if doc_id in relevant:
            return rank
    return None


def summarize_latency_ms(samples_ms: Sequence[float]) -> dict[str, float]:
    """Summarize latency samples (in milliseconds) with mean, p95, min, and max."""
    if not samples_ms:
        return {"mean_ms": 0.0, "p95_ms": 0.0, "min_ms": 0.0, "max_ms": 0.0, "n": 0}
    arr = np.asarray(samples_ms, dtype=np.float64)
    return {
        "mean_ms": round(float(np.mean(arr)), 4),
        "p95_ms": round(float(np.percentile(arr, 95)), 4),
        "min_ms": round(float(np.min(arr)), 4),
        "max_ms": round(float(np.max(arr)), 4),
        "n": int(arr.size),
    }


def measure_latency_ms(
    retrieve_fn: Callable[[str], Any],
    queries: Sequence[str],
    warmup: int = 5,
    repeats: int = 3,
) -> dict[str, float]:
    """Measure per-query retrieval latency in ms after warmup calls."""
    if not queries:
        return summarize_latency_ms([])
    for i in range(warmup):
        retrieve_fn(queries[i % len(queries)])

    samples: list[float] = []
    for _ in range(repeats):
        for q in queries:
            start = time.perf_counter()
            retrieve_fn(q)
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            samples.append(elapsed_ms)
    return summarize_latency_ms(samples)


def aggregate_metrics(records: Sequence[dict[str, Any]]) -> dict[str, float]:
    """Aggregate per-query metric dicts into Hit@1, Hit@3, Hit@5, and MRR."""
    n = len(records)
    if n == 0:
        return {"n": 0, "hit_at_1": 0.0, "hit_at_3": 0.0, "hit_at_5": 0.0, "mrr": 0.0}
    return {
        "n": n,
        "hit_at_1": round(sum(r["hit_at_1"] for r in records) / n, 4),
        "hit_at_3": round(sum(r["hit_at_3"] for r in records) / n, 4),
        "hit_at_5": round(sum(r["hit_at_5"] for r in records) / n, 4),
        "mrr": round(sum(r["rr"] for r in records) / n, 4),
    }
