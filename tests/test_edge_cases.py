"""Edge-case tests for chunking, validation guards, and grounded answer fallbacks."""

import pytest

from app.answer import assemble_grounded_answer
from app.index import LocalLSADenseEncoder, chunk_documents
from app.metrics import aggregate_metrics, hit_rate_at_k, measure_latency_ms, reciprocal_rank
from app.retrievers import BM25Retriever, LocalOverlapReranker, reciprocal_rank_fusion
from app.schemas import Document


def test_chunk_documents_splits_long_doc_with_overlap() -> None:
    long_text = " ".join(f"word{i}" for i in range(150))
    doc = Document(doc_id="long", title="Long Doc", category="test", text=long_text)
    chunks = chunk_documents([doc], max_words=60, overlap_words=10)
    assert len(chunks) >= 3
    assert chunks[0].chunk_id == "long#0"
    assert chunks[1].chunk_id == "long#1"
    # Confirm overlap: last 10 words of chunk 0 equal first 10 words of chunk 1
    assert chunks[0].text.split()[-10:] == chunks[1].text.split()[:10]


def test_chunk_documents_rejects_invalid_window() -> None:
    doc = Document(doc_id="d", title="D", category="test", text="hello world")
    with pytest.raises(ValueError):
        chunk_documents([doc], max_words=0)
    with pytest.raises(ValueError):
        chunk_documents([doc], max_words=10, overlap_words=10)


def test_encoder_and_metric_guards() -> None:
    enc = LocalLSADenseEncoder()
    with pytest.raises(RuntimeError):
        enc.encode_query("unfit query")

    assert hit_rate_at_k(["a"], [], k=1) == 0.0
    assert reciprocal_rank(["a"], []) == 0.0
    with pytest.raises(ValueError):
        hit_rate_at_k(["a"], ["a"], k=0)
    assert measure_latency_ms(lambda q: q, [])["n"] == 0
    assert aggregate_metrics([])["n"] == 0


def test_rrf_and_empty_answer_and_reranker_guards() -> None:
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([["a"]], rrf_k=-1)

    ans = assemble_grounded_answer("missing", [])
    assert ans["citations"] == []
    assert "No supporting documents" in str(ans["answer"])

    assert LocalOverlapReranker().score_pairs("q", []) == []


def test_bm25_rejects_invalid_hyperparameters() -> None:
    from app.index import SearchIndex, load_corpus

    idx = SearchIndex.build(load_corpus("data/corpus.jsonl"))
    with pytest.raises(ValueError):
        BM25Retriever(idx, k1=-0.1)
    with pytest.raises(ValueError):
        BM25Retriever(idx, b=1.5)
