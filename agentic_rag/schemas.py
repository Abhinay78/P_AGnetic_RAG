"""Shared records for documents, retrieval hits, and agent answers."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass
class Chunk:
    id: str
    document_id: str
    name: str
    source: str
    title: str
    heading: str
    position: int
    text: str
    search_text: str


@dataclass
class Hit:
    chunk: Chunk
    score: float
    dense: float
    lexical: float


@dataclass
class Citation:
    n: int
    name: str
    title: str
    heading: str
    excerpt: str
    score: float
    chunk_id: str


@dataclass
class Step:
    name: str
    detail: str


@dataclass
class IngestResult:
    name: str
    chunks: int
    status: str


@dataclass
class Answer:
    question: str
    text: str
    route: str
    rewritten: str
    citations: list[Citation] = field(default_factory=list)
    steps: list[Step] = field(default_factory=list)
    support: float = 0.0
    session_id: str = ""
    elapsed_ms: int = 0

    def to_dict(self) -> dict:
        return asdict(self)
