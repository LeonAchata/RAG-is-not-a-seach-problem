"""Unified registry for the 6 RAG retrieval pipelines evaluated in the talk (Slide 21)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from .adaptive import AdaptiveRetriever
from .bm25 import BM25Retriever
from .corpus import DocumentChunk, RetrievedItem
from .dense import DenseRetriever
from .fusion import reciprocal_rank_fusion
from .reranker import CrossEncoderReranker


@dataclass(frozen=True)
class PipelineSpec:
    """Metadata and callable entry point for a retrieval pipeline."""

    code: str
    name: str
    description: str
    relative_cost: str
    search: Callable[[str, int], list[RetrievedItem]]


def build_pipelines(
    chunks: list[DocumentChunk],
    *,
    backend: str = "local",
) -> list[PipelineSpec]:
    """Build Pipelines A through F on the exact same corpus."""
    dense_raw = DenseRetriever(chunks, use_context=False, backend=backend)
    bm25_raw = BM25Retriever(chunks, use_context=False)
    reranker_raw = CrossEncoderReranker(use_context=False, backend=backend)

    dense_ctx = DenseRetriever(chunks, use_context=True, backend=backend)
    bm25_ctx = BM25Retriever(chunks, use_context=True)
    reranker_ctx = CrossEncoderReranker(use_context=True, backend=backend)

    adaptive = AdaptiveRetriever(chunks, backend=backend)

    def hybrid_raw(query: str, top_k: int = 10) -> list[RetrievedItem]:
        return reciprocal_rank_fusion(
            {"bm25": bm25_raw.search(query, top_k=25), "dense": dense_raw.search(query, top_k=25)},
            top_k=top_k,
        )

    def hybrid_rerank(query: str, top_k: int = 10) -> list[RetrievedItem]:
        pool = hybrid_raw(query, top_k=20)
        return reranker_raw.rerank(query, pool, top_k=top_k)

    def contextual_hybrid_rerank(query: str, top_k: int = 10) -> list[RetrievedItem]:
        pool = reciprocal_rank_fusion(
            {"bm25": bm25_ctx.search(query, top_k=25), "dense": dense_ctx.search(query, top_k=25)},
            top_k=20,
        )
        return reranker_ctx.rerank(query, pool, top_k=top_k)

    return [
        PipelineSpec(
            code="A",
            name="Dense only",
            description="Generation 1 — Naive semantic vector search",
            relative_cost="Low",
            search=dense_raw.search,
        ),
        PipelineSpec(
            code="B",
            name="BM25 only",
            description="Classic sparse lexical retrieval (Okapi BM25)",
            relative_cost="Very Low",
            search=bm25_raw.search,
        ),
        PipelineSpec(
            code="C",
            name="Hybrid (BM25 + Dense)",
            description="Generation 2 — Parallel sparse + dense with Reciprocal Rank Fusion",
            relative_cost="Low+",
            search=hybrid_raw,
        ),
        PipelineSpec(
            code="D",
            name="Hybrid + Reranker",
            description="Retrieve broadly (top 20), rerank carefully with cross-encoder",
            relative_cost="Medium",
            search=hybrid_rerank,
        ),
        PipelineSpec(
            code="E",
            name="Contextual Hybrid + Reranker",
            description="Generation 3 — Document-contextualized chunks indexed in BM25 & dense + rerank",
            relative_cost="Medium+",
            search=contextual_hybrid_rerank,
        ),
        PipelineSpec(
            code="F",
            name="Adaptive / Query-Aware",
            description="Generation 4 — Query planning, decomposition, metadata filtering & routing",
            relative_cost="High",
            search=adaptive.search,
        ),
    ]
