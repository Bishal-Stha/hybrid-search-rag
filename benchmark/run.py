"""Head-to-head benchmark: BM25 vs. Vector vs. Hybrid RRF vs. Hybrid + Rerank."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from app.answer import assemble_grounded_answer
from app.index import LocalLSADenseEncoder, SearchIndex, load_corpus, load_questions
from app.metrics import (
    aggregate_metrics,
    first_relevant_rank,
    hit_rate_at_k,
    measure_latency_ms,
    reciprocal_rank,
)
from app.retrievers import (
    BM25Retriever,
    HybridRRFRetriever,
    HybridRerankRetriever,
    Retriever,
    VectorRetriever,
)
from app.schemas import QueryExample

QUERY_TYPE_ORDER = ["exact_term", "paraphrase", "multi_hop", "mixed"]


def _evaluate_retriever(
    retriever: Retriever,
    questions: list[QueryExample],
    top_k: int = 5,
    warmup: int = 5,
    repeats: int = 3,
) -> dict[str, Any]:
    per_query: list[dict[str, Any]] = []
    for q in questions:
        hits = retriever.retrieve(q.query, top_k=top_k)
        doc_ids = [h.doc_id for h in hits]
        per_query.append(
            {
                "query_id": q.query_id,
                "query": q.query,
                "query_type": q.query_type,
                "relevant_doc_ids": q.relevant_doc_ids,
                "retrieved_doc_ids": doc_ids,
                "first_relevant_rank": first_relevant_rank(doc_ids, q.relevant_doc_ids),
                "hit_at_1": hit_rate_at_k(doc_ids, q.relevant_doc_ids, k=1),
                "hit_at_3": hit_rate_at_k(doc_ids, q.relevant_doc_ids, k=3),
                "hit_at_5": hit_rate_at_k(doc_ids, q.relevant_doc_ids, k=5),
                "rr": reciprocal_rank(doc_ids, q.relevant_doc_ids),
            }
        )

    overall = aggregate_metrics(per_query)
    by_type: dict[str, dict[str, float]] = {}
    for qtype in QUERY_TYPE_ORDER:
        subset = [r for r in per_query if r["query_type"] == qtype]
        if subset:
            by_type[qtype] = aggregate_metrics(subset)

    latency = measure_latency_ms(
        lambda text: retriever.retrieve(text, top_k=top_k),
        [q.query for q in questions],
        warmup=warmup,
        repeats=repeats,
    )

    return {
        "name": retriever.name,
        "overall": overall,
        "by_query_type": by_type,
        "latency_ms": latency,
        "per_query": per_query,
    }


def _select_worked_examples(
    results_by_name: dict[str, dict[str, Any]],
    questions: list[QueryExample],
) -> dict[str, list[dict[str, Any]]]:
    q_by_id = {q.query_id: q for q in questions}
    bm25_pq = {r["query_id"]: r for r in results_by_name["bm25"]["per_query"]}
    vec_pq = {r["query_id"]: r for r in results_by_name["vector"]["per_query"]}
    rrf_pq = {r["query_id"]: r for r in results_by_name["hybrid_rrf"]["per_query"]}
    rerank_pq = {r["query_id"]: r for r in results_by_name["hybrid_rerank"]["per_query"]}

    vector_missed_hybrid_hit: list[dict[str, Any]] = []
    hybrid_beat_both: list[dict[str, Any]] = []
    hybrid_tied_or_hurt: list[dict[str, Any]] = []

    def _pack(qid: str) -> dict[str, Any]:
        q = q_by_id[qid]
        return {
            "query_id": qid,
            "query": q.query,
            "query_type": q.query_type,
            "relevant_doc_ids": q.relevant_doc_ids,
            "bm25": {
                "top3": bm25_pq[qid]["retrieved_doc_ids"][:3],
                "first_rank": bm25_pq[qid]["first_relevant_rank"],
            },
            "vector": {
                "top3": vec_pq[qid]["retrieved_doc_ids"][:3],
                "first_rank": vec_pq[qid]["first_relevant_rank"],
            },
            "hybrid_rrf": {
                "top3": rrf_pq[qid]["retrieved_doc_ids"][:3],
                "first_rank": rrf_pq[qid]["first_relevant_rank"],
            },
            "hybrid_rerank": {
                "top3": rerank_pq[qid]["retrieved_doc_ids"][:3],
                "first_rank": rerank_pq[qid]["first_relevant_rank"],
            },
        }

    for q in questions:
        qid = q.query_id
        v_hit5 = vec_pq[qid]["hit_at_5"]
        v_hit1 = vec_pq[qid]["hit_at_1"]
        h_hit1 = rrf_pq[qid]["hit_at_1"]
        h_hit5 = rrf_pq[qid]["hit_at_5"]
        b_rr = bm25_pq[qid]["rr"]
        v_rr = vec_pq[qid]["rr"]
        h_rr = rrf_pq[qid]["rr"]

        if v_hit5 == 0.0 and h_hit5 == 1.0:
            vector_missed_hybrid_hit.append(_pack(qid))
        elif v_hit1 == 0.0 and h_hit1 == 1.0 and len(vector_missed_hybrid_hit) < 4:
            vector_missed_hybrid_hit.append(_pack(qid))

        best_single = max(b_rr, v_rr)
        if h_rr > best_single:
            hybrid_beat_both.append(_pack(qid))
        elif h_rr < best_single:
            hybrid_tied_or_hurt.append(_pack(qid))

    # Prioritize cases where vector missed top-5 completely first
    vector_missed_hybrid_hit.sort(
        key=lambda ex: (
            0 if ex["vector"]["first_rank"] is None else 1,
            ex["query_id"],
        )
    )
    hybrid_beat_both.sort(key=lambda ex: ex["query_id"])
    hybrid_tied_or_hurt.sort(key=lambda ex: ex["query_id"])

    return {
        "hybrid_beat_both": hybrid_beat_both[:4],
        "vector_missed_hybrid_hit": vector_missed_hybrid_hit[:4],
        "hybrid_hurt_vs_best_single": hybrid_tied_or_hurt[:4],
    }


def _format_text_report(payload: dict[str, Any]) -> str:
    lines: list[str] = []
    meta = payload["metadata"]
    lines.append("Hybrid Search RAG Benchmark Report")
    lines.append("=" * 72)
    lines.append(
        f"Docs: {meta['num_docs']} | Chunks: {meta['num_chunks']} | "
        f"Questions: {meta['num_questions']} {meta['query_type_counts']}"
    )
    lines.append(
        f"Dense backend: {meta['dense_backend']} (dim={meta['dense_dim']}) | "
        f"Reranker: {meta['rerank_backend']} | RRF k={meta['rrf_k']} | "
        f"BM25 k1={meta['bm25_k1']}, b={meta['bm25_b']}"
    )
    lines.append("")
    lines.append("Overall Results (top_k=5)")
    lines.append("-" * 72)
    lines.append(
        f"{'Retriever':<16} {'Hit@1':>7} {'Hit@3':>7} {'Hit@5':>7} {'MRR':>7} "
        f"{'Mean ms':>9} {'P95 ms':>9}"
    )
    for name in ["bm25", "vector", "hybrid_rrf", "hybrid_rerank"]:
        res = payload["results"][name]
        ov = res["overall"]
        lat = res["latency_ms"]
        lines.append(
            f"{name:<16} {ov['hit_at_1']:>7.3f} {ov['hit_at_3']:>7.3f} {ov['hit_at_5']:>7.3f} "
            f"{ov['mrr']:>7.3f} {lat['mean_ms']:>9.3f} {lat['p95_ms']:>9.3f}"
        )

    lines.append("")
    lines.append("MRR / Hit@1 / Hit@5 by Query Type")
    lines.append("-" * 72)
    for qtype in QUERY_TYPE_ORDER:
        lines.append(f"[{qtype}]")
        for name in ["bm25", "vector", "hybrid_rrf", "hybrid_rerank"]:
            bt = payload["results"][name]["by_query_type"].get(qtype)
            if not bt:
                continue
            lines.append(
                f"  {name:<16} n={int(bt['n']):<2}  Hit@1={bt['hit_at_1']:.3f}  "
                f"Hit@3={bt['hit_at_3']:.3f}  Hit@5={bt['hit_at_5']:.3f}  MRR={bt['mrr']:.3f}"
            )

    lines.append("")
    lines.append("Side-by-Side Worked Examples: Hybrid RRF Beat Both Single Retrievers")
    lines.append("-" * 72)
    beat = payload["worked_examples"]["hybrid_beat_both"]
    if not beat:
        lines.append("- None on this question set.")
    else:
        for ex in beat:
            lines.append(f"- {ex['query_id']} ({ex['query_type']}): \"{ex['query']}\"")
            lines.append(f"  expected:      {ex['relevant_doc_ids']}")
            lines.append(f"  bm25:          rank={ex['bm25']['first_rank']} top3={ex['bm25']['top3']}")
            lines.append(f"  vector:        rank={ex['vector']['first_rank']} top3={ex['vector']['top3']}")
            lines.append(f"  hybrid_rrf:    rank={ex['hybrid_rrf']['first_rank']} top3={ex['hybrid_rrf']['top3']}")
            lines.append(f"  hybrid_rerank: rank={ex['hybrid_rerank']['first_rank']} top3={ex['hybrid_rerank']['top3']}")

    lines.append("")
    lines.append("Side-by-Side Worked Examples: Vector Missed, Hybrid Hit")
    lines.append("-" * 72)
    for ex in payload["worked_examples"]["vector_missed_hybrid_hit"]:
        lines.append(f"- {ex['query_id']} ({ex['query_type']}): \"{ex['query']}\"")
        lines.append(f"  expected:      {ex['relevant_doc_ids']}")
        lines.append(f"  bm25:          rank={ex['bm25']['first_rank']} top3={ex['bm25']['top3']}")
        lines.append(f"  vector:        rank={ex['vector']['first_rank']} top3={ex['vector']['top3']}")
        lines.append(f"  hybrid_rrf:    rank={ex['hybrid_rrf']['first_rank']} top3={ex['hybrid_rrf']['top3']}")
        lines.append(f"  hybrid_rerank: rank={ex['hybrid_rerank']['first_rank']} top3={ex['hybrid_rerank']['top3']}")

    lines.append("")
    lines.append("Honest Cases: Hybrid Hurt vs Best Single Retriever")
    lines.append("-" * 72)
    hurt = payload["worked_examples"]["hybrid_hurt_vs_best_single"]
    if not hurt:
        lines.append("- None on this question set.")
    else:
        for ex in hurt:
            lines.append(f"- {ex['query_id']} ({ex['query_type']}): \"{ex['query']}\"")
            lines.append(f"  expected:      {ex['relevant_doc_ids']}")
            lines.append(f"  bm25:          rank={ex['bm25']['first_rank']} top3={ex['bm25']['top3']}")
            lines.append(f"  vector:        rank={ex['vector']['first_rank']} top3={ex['vector']['top3']}")
            lines.append(f"  hybrid_rrf:    rank={ex['hybrid_rrf']['first_rank']} top3={ex['hybrid_rrf']['top3']}")
            lines.append(f"  hybrid_rerank: rank={ex['hybrid_rerank']['first_rank']} top3={ex['hybrid_rerank']['top3']}")

    sample = payload["sample_grounded_answer"]
    lines.append("")
    lines.append(f"Sample Grounded Answer (winner={payload['winner']})")
    lines.append("-" * 72)
    lines.append(f"Q: {sample['query']}")
    lines.append(f"A: {sample['answer']}")
    lines.append(f"Citations: {[c['doc_id'] for c in sample['citations']]}")
    lines.append("")
    return "\n".join(lines)


def run_benchmark(
    corpus_path: str | Path = "data/corpus.jsonl",
    questions_path: str | Path = "data/questions.jsonl",
    output_dir: str | Path = "results",
    rrf_k: int = 60,
    bm25_k1: float = 1.5,
    bm25_b: float = 0.75,
    candidate_k: int = 20,
    top_k: int = 5,
    n_components: int = 20,
    warmup: int = 5,
    repeats: int = 3,
) -> dict[str, Any]:
    docs = load_corpus(corpus_path)
    questions = load_questions(questions_path)
    encoder = LocalLSADenseEncoder(n_components=n_components, random_state=42)
    index = SearchIndex.build(docs, dense_encoder=encoder)

    retrievers: list[Retriever] = [
        BM25Retriever(index, k1=bm25_k1, b=bm25_b),
        VectorRetriever(index),
        HybridRRFRetriever(index, rrf_k=rrf_k, candidate_k=candidate_k, bm25_k1=bm25_k1, bm25_b=bm25_b),
        HybridRerankRetriever(index, rrf_k=rrf_k, candidate_k=candidate_k, bm25_k1=bm25_k1, bm25_b=bm25_b),
    ]

    results: dict[str, dict[str, Any]] = {}
    for retriever in retrievers:
        results[retriever.name] = _evaluate_retriever(
            retriever,
            questions,
            top_k=top_k,
            warmup=warmup,
            repeats=repeats,
        )

    winner = max(
        results.values(),
        key=lambda r: (r["overall"]["mrr"], r["overall"]["hit_at_5"], r["overall"]["hit_at_1"]),
    )["name"]
    winner_retriever = next(r for r in retrievers if r.name == winner)
    sample_q = next((q for q in questions if q.query_type == "mixed"), questions[0])
    sample_hits = winner_retriever.retrieve(sample_q.query, top_k=3)
    sample_answer = assemble_grounded_answer(sample_q.query, sample_hits, max_sentences=3)

    payload: dict[str, Any] = {
        "metadata": {
            "num_docs": len(docs),
            "num_chunks": len(index.chunks),
            "num_questions": len(questions),
            "query_type_counts": dict(Counter(q.query_type for q in questions)),
            "dense_backend": index.dense_encoder.backend_name,
            "dense_dim": int(index.dense_matrix.shape[1]),
            "rerank_backend": "local_overlap",
            "rrf_k": rrf_k,
            "bm25_k1": bm25_k1,
            "bm25_b": bm25_b,
            "candidate_k": candidate_k,
            "top_k": top_k,
            "warmup": warmup,
            "repeats": repeats,
        },
        "winner": winner,
        "results": results,
        "worked_examples": _select_worked_examples(results, questions),
        "sample_grounded_answer": sample_answer,
    }

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "benchmark.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (out / "benchmark.txt").write_text(_format_text_report(payload), encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run hybrid-search-rag head-to-head benchmark.")
    parser.add_argument("--corpus", default="data/corpus.jsonl")
    parser.add_argument("--questions", default="data/questions.jsonl")
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--rrf-k", type=int, default=60)
    parser.add_argument("--bm25-k1", type=float, default=1.5)
    parser.add_argument("--bm25-b", type=float, default=0.75)
    parser.add_argument("--candidate-k", type=int, default=20)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--n-components", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()

    payload = run_benchmark(
        corpus_path=args.corpus,
        questions_path=args.questions,
        output_dir=args.output_dir,
        rrf_k=args.rrf_k,
        bm25_k1=args.bm25_k1,
        bm25_b=args.bm25_b,
        candidate_k=args.candidate_k,
        top_k=args.top_k,
        n_components=args.n_components,
        warmup=args.warmup,
        repeats=args.repeats,
    )
    print(_format_text_report(payload))


if __name__ == "__main__":
    main()
