"""Typed data structures and loaders for the technical manuals RAG corpus."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


ROOT_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = ROOT_DIR / "dataset"


@dataclass(frozen=True)
class DocumentChunk:
    """Single retrievable chunk from the technical manuals corpus."""

    id: str
    doc_id: str
    title: str
    device: str
    category: str
    year: int
    text: str
    context_prefix: str
    concepts: tuple[str, ...] = ()

    @property
    def contextualized_text(self) -> str:
        """Chunk prepended with document-level context (Anthropic Contextual Retrieval)."""
        return f"{self.context_prefix}\n{self.text}"


@dataclass(frozen=True)
class EvalQuery:
    """Labeled benchmark query with ground-truth relevant chunk IDs."""

    id: str
    category: str
    query: str
    relevant_ids: tuple[str, ...]
    expected_answer: str
    talk_slide: str
    failure_mode: str


@dataclass
class RetrievedItem:
    """Ranked retrieval result with score and optional diagnostic trace."""

    chunk: DocumentChunk
    score: float
    rank: int = 0
    trace: dict[str, Any] = field(default_factory=dict)


def load_corpus(path: Path | None = None) -> list[DocumentChunk]:
    """Load technical manual chunks from JSON."""
    corpus_path = path or (DATASET_DIR / "manuals_corpus.json")
    raw = json.loads(corpus_path.read_text(encoding="utf-8"))
    return [
        DocumentChunk(
            id=item["id"],
            doc_id=item["doc_id"],
            title=item["title"],
            device=item["device"],
            category=item["category"],
            year=int(item["year"]),
            text=item["text"],
            context_prefix=item["context_prefix"],
            concepts=tuple(item.get("concepts", ())),
        )
        for item in raw
    ]


def load_queries(path: Path | None = None) -> list[EvalQuery]:
    """Load labeled evaluation queries from JSON."""
    queries_path = path or (DATASET_DIR / "eval_queries.json")
    raw = json.loads(queries_path.read_text(encoding="utf-8"))
    return [
        EvalQuery(
            id=item["id"],
            category=item["category"],
            query=item["query"],
            relevant_ids=tuple(item["relevant_ids"]),
            expected_answer=item["expected_answer"],
            talk_slide=item["talk_slide"],
            failure_mode=item["failure_mode"],
        )
        for item in raw
    ]
