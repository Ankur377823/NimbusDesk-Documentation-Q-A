from datetime import date
from typing import Literal, Optional
from pydantic import BaseModel, Field


class Chunk(BaseModel):
    chunk_id: str
    doc_id: str
    title: str
    section: Optional[str] = None
    page: Optional[int] = None
    version: Optional[str] = None
    last_updated: Optional[date] = None
    source_path: str
    text: str


class Citation(BaseModel):
    chunk_id: str
    doc_id: str
    title: str
    section: Optional[str] = None
    page: Optional[int] = None
    excerpt: str


class Answer(BaseModel):
    status: Literal["answered", "conflict", "not_found", "needs_clarification"]
    answer: Optional[str] = None
    citations: list[Citation] = Field(default_factory=list)
    confidence: float = 0.0
    clarifying_question: Optional[str] = None