"""Pydantic data models for documents, chunks, queries, and retrieval results."""

from typing import Literal
from pydantic import BaseModel, Field

QueryType = Literal["exact_term", "paraphrase", "multi_hop", "mixed"]


class Document(BaseModel):
    doc_id: str
    title: str
    category: str
    tags: list[str] = Field(default_factory=list)
    source: str = "self-authored-sample-corpus"
    text: str


class Chunk(BaseModel):
    chunk_id: str
    doc_id: str
    title: str
    category: str
    text: str
    chunk_index: int = 0


class QueryExample(BaseModel):
    query_id: str
    query: str
    query_type: QueryType
    relevant_doc_ids: list[str]
    notes: str = ""


class RetrievalHit(BaseModel):
    chunk_id: str
    doc_id: str
    title: str
    score: float
    rank: int
    text: str
    retriever: str
