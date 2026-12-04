"""Query Understanding, Decomposition, and Adaptive Retrieval Routing (Pipeline F)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .bm25 import BM25Retriever
from .corpus import DocumentChunk, RetrievedItem
from .dense import DenseRetriever
from .fusion import reciprocal_rank_fusion
from .reranker import CrossEncoderReranker


EXACT_ID_RE = re.compile(
    r"\b(?:[A-Z]{1,4}-\d+[A-Z0-9-]*|[A-Z]+\d+[A-Z0-9]*-[A-Z0-9]+|IEC\s+\d{4,5}-\d+|ISO\s+\d{4,5})\b"
)
YEAR_RE = re.compile(r"\b(20\d{2})\b")


@dataclass
class SubTask:
    """Single decomposed retrieval task emitted by the query planner."""

    sub_query: str
    device_filter: str | None = None
    year_filter: int | None = None
    strategy: str = "contextual_hybrid"


@dataclass
class QueryPlan:
    """Inspectable routing decision produced before touching any index."""

    original_query: str
    query_type: str
    detected_identifiers: list[str] = field(default_factory=list)
    detected_years: list[int] = field(default_factory=list)
    sub_tasks: list[SubTask] = field(default_factory=list)
    rationale: str = ""


class AdaptiveRetriever:
    """Query-aware adaptive retrieval router.

    Instead of blindly sending every question through one fixed vector search:
    1. Inspect the query (identifiers, entities, temporal constraints, multi-part comparisons).
    2. Choose the cheapest strategy that matches the query's failure mode:
       - Exact identifier -> BM25-heavy Contextual Hybrid + Rerank
       - Conceptual paraphrase -> Dense-heavy Contextual Hybrid + Rerank
       - Multi-part / comparative temporal query -> Decompose into sub-tasks + metadata filters + RRF
    """

    def __init__(
        self,
        chunks: list[DocumentChunk],
        *,
        backend: str = "local",
    ) -> None:
        self.chunks = chunks
        self.bm25 = BM25Retriever(chunks, use_context=True)
        self.dense = DenseRetriever(chunks, use_context=True, backend=backend)
        self.reranker = CrossEncoderReranker(use_context=True, backend=backend)

    def plan(self, query: str) -> QueryPlan:
        low = query.lower()
        identifiers = EXACT_ID_RE.findall(query)
        years = [int(y) for y in YEAR_RE.findall(query)]

        # Detect multi-hop comparative / temporal queries (Slide 16 example)
        has_compare = any(k in low for k in ("compare", "versus", "vs.", "difference between", "changed after"))
        has_mri = "mri" in low
        has_ct = re.search(r"\bct\b", low) is not None

        if has_compare and has_mri and has_ct:
            tasks = [
                SubTask(sub_query="MRI preventive maintenance requirements 2023 baseline", device_filter="MRI", year_filter=2023),
                SubTask(sub_query="MRI preventive maintenance changes 2025 post-2024 update", device_filter="MRI", year_filter=2025),
                SubTask(sub_query="CT scanner preventive maintenance requirements 2023 baseline", device_filter="CT", year_filter=2023),
                SubTask(sub_query="CT scanner preventive maintenance changes 2025 post-2024 update", device_filter="CT", year_filter=2025),
            ]
            return QueryPlan(
                original_query=query,
                query_type="multi_hop_comparison",
                detected_identifiers=identifiers,
                detected_years=years,
                sub_tasks=tasks,
                rationale="Multi-entity temporal comparison detected -> decompose into 4 device/revision sub-queries with metadata filtering.",
            )

        if identifiers and len(query.split()) <= 10:
            return QueryPlan(
                original_query=query,
                query_type="exact_identifier",
                detected_identifiers=identifiers,
                detected_years=years,
                sub_tasks=[SubTask(sub_query=query, strategy="bm25_primary")],
                rationale=f"Exact identifier(s) {identifiers} detected -> prioritize contextual BM25 lexical precision.",
            )

        if identifiers:
            return QueryPlan(
                original_query=query,
                query_type="mixed_technical",
                detected_identifiers=identifiers,
                detected_years=years,
                sub_tasks=[SubTask(sub_query=query, strategy="contextual_hybrid_rerank")],
                rationale=f"Exact identifier(s) {identifiers} + procedural/semantic intent -> contextual hybrid + reranker.",
            )

        return QueryPlan(
            original_query=query,
            query_type="semantic_or_contextual",
            detected_identifiers=[],
            detected_years=years,
            sub_tasks=[SubTask(sub_query=query, strategy="dense_weighted_contextual_rerank")],
            rationale="Natural-language / paraphrase question without exact codes -> dense-weighted contextual hybrid + reranker.",
        )

    def _run_subtask(self, task: SubTask, pool_size: int = 20) -> list[RetrievedItem]:
        bm25_hits = self.bm25.search(task.sub_query, top_k=pool_size)
        dense_hits = self.dense.search(task.sub_query, top_k=pool_size)

        if task.device_filter is not None:
            bm25_hits = [h for h in bm25_hits if h.chunk.device.lower() == task.device_filter.lower()]
            dense_hits = [h for h in dense_hits if h.chunk.device.lower() == task.device_filter.lower()]
        if task.year_filter is not None:
            bm25_hits = [h for h in bm25_hits if h.chunk.year == task.year_filter]
            dense_hits = [h for h in dense_hits if h.chunk.year == task.year_filter]

        if task.strategy == "bm25_primary":
            weights = {"bm25": 1.6, "dense": 0.7}
        elif task.strategy == "dense_weighted_contextual_rerank":
            weights = {"bm25": 0.9, "dense": 1.4}
        else:
            weights = {"bm25": 1.1, "dense": 1.0}

        fused = reciprocal_rank_fusion(
            {"bm25": bm25_hits, "dense": dense_hits},
            weights=weights,
            top_k=min(15, max(1, len(bm25_hits) + len(dense_hits))),
        )
        return self.reranker.rerank(task.sub_query, fused, top_k=10)

    def search_with_plan(self, query: str, top_k: int = 10) -> tuple[QueryPlan, list[RetrievedItem]]:
        plan = self.plan(query)

        if len(plan.sub_tasks) == 1:
            results = self._run_subtask(plan.sub_tasks[0])[:top_k]
            for r in results:
                r.trace["query_type"] = plan.query_type
            return plan, results

        # Multi-hop: collect top evidence from each decomposed sub-task, then fuse
        sub_lists: dict[str, list[RetrievedItem]] = {}
        for idx, task in enumerate(plan.sub_tasks, start=1):
            sub_lists[f"subtask_{idx}"] = self._run_subtask(task, pool_size=len(self.chunks))[:4]

        merged = reciprocal_rank_fusion(sub_lists, k=15, top_k=top_k)
        for item in merged:
            item.trace["query_type"] = plan.query_type
            item.trace["sub_tasks"] = len(plan.sub_tasks)
        return plan, merged

    def search(self, query: str, top_k: int = 10) -> list[RetrievedItem]:
        _, results = self.search_with_plan(query, top_k=top_k)
        return results
