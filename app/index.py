"""Corpus loading, chunking, and dual index builder (BM25 + dense vectors)."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
from scipy.sparse import hstack
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from app.schemas import Chunk, Document, QueryExample

# Preserves identifiers like ERR_TIMED_OUT, http-429, pg_stat_activity, X-Signature-256,
# dot-qualified names like hmac.compare_digest, and env assignments split cleanly on '='.
TOKEN_PATTERN = re.compile(r"[A-Za-z0-9]+(?:[._-][A-Za-z0-9]+)*")


def tokenize(text: str) -> list[str]:
    """Lowercase tokenizer preserving underscores, hyphens, and dotted identifiers.

    Examples:
        "ERR_TIMED_OUT" -> ["err_timed_out"]
        "http-429" -> ["http-429"]
        "PYTHONASYNCIODEBUG=1" -> ["pythonasynciodebug", "1"]
        "hmac.compare_digest" -> ["hmac.compare_digest"]
    """
    return [tok.lower() for tok in TOKEN_PATTERN.findall(text)]


def load_corpus(path: str | Path) -> list[Document]:
    docs: list[Document] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                docs.append(Document.model_validate(json.loads(line)))
    return docs


def load_questions(path: str | Path) -> list[QueryExample]:
    questions: list[QueryExample] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                questions.append(QueryExample.model_validate(json.loads(line)))
    return questions


def chunk_documents(
    docs: list[Document],
    max_words: int = 120,
    overlap_words: int = 20,
) -> list[Chunk]:
    """Split documents into deterministic word-window chunks."""
    if max_words <= 0:
        raise ValueError("max_words must be positive")
    if overlap_words < 0 or overlap_words >= max_words:
        raise ValueError("overlap_words must satisfy 0 <= overlap_words < max_words")

    chunks: list[Chunk] = []
    step = max_words - overlap_words
    for doc in docs:
        header = f"{doc.title}. "
        words = (header + doc.text).split()
        if len(words) <= max_words:
            chunks.append(
                Chunk(
                    chunk_id=f"{doc.doc_id}#0",
                    doc_id=doc.doc_id,
                    title=doc.title,
                    category=doc.category,
                    text=" ".join(words),
                    chunk_index=0,
                )
            )
            continue

        idx = 0
        for start in range(0, len(words), step):
            window = words[start : start + max_words]
            if not window:
                break
            chunks.append(
                Chunk(
                    chunk_id=f"{doc.doc_id}#{idx}",
                    doc_id=doc.doc_id,
                    title=doc.title,
                    category=doc.category,
                    text=" ".join(window),
                    chunk_index=idx,
                )
            )
            idx += 1
            if start + max_words >= len(words):
                break
    return chunks


class DenseEncoder(Protocol):
    backend_name: str

    def fit_encode(self, texts: list[str]) -> np.ndarray: ...

    def encode_query(self, query: str) -> np.ndarray: ...


class LocalLSADenseEncoder:
    """Deterministic zero-download dense encoder using TF-IDF (word + char) + TruncatedSVD.

    This produces L2-normalized semantic vectors locally with zero network downloads.
    It captures broad co-occurrence topics and morphological similarity, while naturally
    attenuating rare singleton error codes during low-rank projection.
    """

    backend_name = "local_lsa_svd"

    def __init__(self, n_components: int = 20, random_state: int = 42) -> None:
        self.n_components = n_components
        self.random_state = random_state
        self.word_vec = TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, 2),
            sublinear_tf=True,
            min_df=2,
            stop_words="english",
            token_pattern=r"(?u)\b[A-Za-z][A-Za-z]+\b",
        )
        self.char_vec = TfidfVectorizer(
            lowercase=True,
            analyzer="char_wb",
            ngram_range=(3, 5),
            sublinear_tf=True,
            min_df=3,
        )
        self._svd: TruncatedSVD | None = None

    def fit_encode(self, texts: list[str]) -> np.ndarray:
        word_mat = self.word_vec.fit_transform(texts)
        char_mat = self.char_vec.fit_transform(texts)
        combined = hstack([word_mat * 1.2, char_mat * 0.8]).tocsr()

        max_dim = max(2, min(self.n_components, combined.shape[0] - 1, combined.shape[1] - 1))
        self._svd = TruncatedSVD(n_components=max_dim, random_state=self.random_state)
        dense = self._svd.fit_transform(combined)
        return normalize(dense, norm="l2").astype(np.float32)

    def encode_query(self, query: str) -> np.ndarray:
        if self._svd is None:
            raise RuntimeError("LocalLSADenseEncoder must be fit before encoding queries.")
        word_q = self.word_vec.transform([query])
        char_q = self.char_vec.transform([query])
        combined = hstack([word_q * 1.2, char_q * 0.8]).tocsr()
        dense = self._svd.transform(combined)
        return normalize(dense, norm="l2")[0].astype(np.float32)


class SentenceTransformerDenseEncoder:
    """Optional pluggable SentenceTransformers encoder (requires extra dependency).

    Not invoked by default so benchmarks run offline and deterministically without
    downloading large transformer weights.
    """

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        self.model_name = model_name
        self.backend_name = f"sentence_transformers:{model_name}"
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "Optional backend 'sentence-transformers' is not installed. "
                "Install it with `pip install sentence-transformers` or use DENSE_BACKEND=local_lsa."
            ) from exc
        self._model = SentenceTransformer(model_name)

    def fit_encode(self, texts: list[str]) -> np.ndarray:
        vecs = self._model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)
        return np.asarray(vecs, dtype=np.float32)

    def encode_query(self, query: str) -> np.ndarray:
        vec = self._model.encode([query], normalize_embeddings=True, convert_to_numpy=True)[0]
        return np.asarray(vec, dtype=np.float32)


@dataclass
class BM25Index:
    """Precomputed inverted index structures for BM25Okapi scoring."""

    doc_tokens: list[list[str]]
    doc_freqs: list[Counter[str]]
    doc_lengths: list[int]
    avgdl: float
    idf: dict[str, float]
    postings: dict[str, list[int]]

    @classmethod
    def build(cls, texts: list[str]) -> "BM25Index":
        n_docs = len(texts)
        doc_tokens = [tokenize(t) for t in texts]
        doc_freqs = [Counter(toks) for toks in doc_tokens]
        doc_lengths = [len(toks) for toks in doc_tokens]
        avgdl = (sum(doc_lengths) / n_docs) if n_docs else 0.0

        postings: dict[str, list[int]] = {}
        for idx, freqs in enumerate(doc_freqs):
            for term in freqs:
                postings.setdefault(term, []).append(idx)

        idf: dict[str, float] = {}
        for term, doc_ids in postings.items():
            df = len(doc_ids)
            # Standard Lucene/BM25+ smoothed IDF variant prevents negative values
            idf[term] = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))

        return cls(
            doc_tokens=doc_tokens,
            doc_freqs=doc_freqs,
            doc_lengths=doc_lengths,
            avgdl=avgdl,
            idf=idf,
            postings=postings,
        )


@dataclass
class SearchIndex:
    """Combined frozen index containing chunks, BM25 index, and dense vectors."""

    chunks: list[Chunk]
    bm25_index: BM25Index
    dense_matrix: np.ndarray
    dense_encoder: DenseEncoder

    @classmethod
    def build(
        cls,
        docs: list[Document],
        dense_encoder: DenseEncoder | None = None,
        max_words: int = 120,
        overlap_words: int = 20,
    ) -> "SearchIndex":
        chunks = chunk_documents(docs, max_words=max_words, overlap_words=overlap_words)
        texts = [c.text for c in chunks]
        bm25_index = BM25Index.build(texts)
        encoder: DenseEncoder = dense_encoder or LocalLSADenseEncoder()
        dense_matrix = encoder.fit_encode(texts)
        return cls(
            chunks=chunks,
            bm25_index=bm25_index,
            dense_matrix=dense_matrix,
            dense_encoder=encoder,
        )
