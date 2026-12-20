"""Unit tests for code-preserving tokenizer, BM25Retriever, and VectorRetriever."""

from app.index import SearchIndex, load_corpus, tokenize
from app.retrievers import BM25Retriever, VectorRetriever


def test_tokenizer_preserves_codes_and_identifiers() -> None:
    text = "Got ERR_TIMED_OUT and http-429 with pg_stat_activity, hmac.compare_digest, PYTHONASYNCIODEBUG=1"
    tokens = tokenize(text)
    assert "err_timed_out" in tokens
    assert "http-429" in tokens
    assert "pg_stat_activity" in tokens
    assert "hmac.compare_digest" in tokens
    assert "pythonasynciodebug" in tokens
    assert "1" in tokens


def test_tokenizer_lowercases_without_breaking_hyphens() -> None:
    assert tokenize("X-Idempotency-Key maxmemory-policy") == [
        "x-idempotency-key",
        "maxmemory-policy",
    ]


def test_bm25_exact_code_hit_and_determinism() -> None:
    docs = load_corpus("data/corpus.jsonl")
    index = SearchIndex.build(docs)
    retriever = BM25Retriever(index, k1=1.5, b=0.75)

    r1 = retriever.retrieve("ERR_TIMED_OUT read_timeout_ms", top_k=5)
    r2 = retriever.retrieve("ERR_TIMED_OUT read_timeout_ms", top_k=5)

    assert r1[0].doc_id == "err-timed-out-client"
    assert [h.doc_id for h in r1] == [h.doc_id for h in r2]
    assert [h.score for h in r1] == [h.score for h in r2]


def test_vector_retriever_returns_normalized_deterministic_hits() -> None:
    docs = load_corpus("data/corpus.jsonl")
    index = SearchIndex.build(docs)
    retriever = VectorRetriever(index)

    r1 = retriever.retrieve("database replication standby synchronization", top_k=5)
    r2 = retriever.retrieve("database replication standby synchronization", top_k=5)

    assert len(r1) == 5
    assert [h.doc_id for h in r1] == [h.doc_id for h in r2]
    assert all(-1.0001 <= h.score <= 1.0001 for h in r1)
    assert [h.rank for h in r1] == [1, 2, 3, 4, 5]
