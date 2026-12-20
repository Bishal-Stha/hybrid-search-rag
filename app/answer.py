"""Grounded cited answer assembly strictly from retrieved chunks."""

from __future__ import annotations

import re
from collections.abc import Sequence

from app.index import tokenize
from app.schemas import RetrievalHit

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")


def _split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_SPLIT.split(text.strip()) if s.strip()]


def assemble_grounded_answer(
    query: str,
    hits: Sequence[RetrievalHit],
    max_sentences: int = 3,
) -> dict[str, object]:
    """Assemble an extractive grounded answer with inline `[doc_id]` citations.

    Every returned sentence is copied verbatim from the retrieved hits so no
    unsupported facts are introduced when running offline without an LLM.
    """
    if not hits:
        return {
            "query": query,
            "answer": "No supporting documents were retrieved for this query.",
            "citations": [],
        }

    q_tokens = set(tokenize(query))
    scored_sentences: list[tuple[float, int, str, str, str]] = []

    for hit_idx, hit in enumerate(hits):
        for sent_idx, sent in enumerate(_split_sentences(hit.text)):
            # Skip bare title echo sentences when richer body sentences exist
            if sent.rstrip(".") == hit.title.rstrip("."):
                continue
            s_tokens = set(tokenize(sent))
            overlap = len(q_tokens & s_tokens) / len(q_tokens) if q_tokens else 0.0
            rank_bonus = 1.0 / (hit_idx + 1)
            score = 0.65 * overlap + 0.35 * rank_bonus
            scored_sentences.append((score, hit_idx * 100 + sent_idx, sent, hit.doc_id, hit.title))

    scored_sentences.sort(key=lambda item: (-item[0], item[1]))

    selected_parts: list[str] = []
    seen_sentences: set[str] = set()
    citations: dict[str, str] = {}

    for _, _, sent, doc_id, title in scored_sentences:
        if sent in seen_sentences:
            continue
        seen_sentences.add(sent)
        selected_parts.append(f"{sent} [{doc_id}]")
        citations[doc_id] = title
        if len(selected_parts) >= max_sentences:
            break

    if not selected_parts:
        top = hits[0]
        selected_parts.append(f"{top.text} [{top.doc_id}]")
        citations[top.doc_id] = top.title

    return {
        "query": query,
        "answer": " ".join(selected_parts),
        "citations": [{"doc_id": doc_id, "title": title} for doc_id, title in citations.items()],
    }
