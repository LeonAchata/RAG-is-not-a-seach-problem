"""Reciprocal Rank Fusion (RRF) for combining heterogeneous ranked retrieval lists."""

from __future__ import annotations

from .corpus import DocumentChunk, RetrievedItem


def reciprocal_rank_fusion(
    ranked_lists: dict[str, list[RetrievedItem]],
    *,
    k: int = 60,
    weights: dict[str, float] | None = None,
    top_k: int = 10,
) -> list[RetrievedItem]:
    """Fuse multiple ranked lists using Reciprocal Rank Fusion (Cormack et al., 2009).

    Formula:
        RRF(d) = sum_i  w_i / (k + rank_i(d))

    Why RRF works well in hybrid RAG:
    - Uses ranks instead of raw scores (no fragile calibration between BM25 and cosine similarity).
    - Rewards documents that appear consistently high across complementary retrievers.
    """
    weights = weights or {name: 1.0 for name in ranked_lists}
    scores: dict[str, float] = {}
    chunks_by_id: dict[str, DocumentChunk] = {}
    ranks_trace: dict[str, dict[str, int]] = {}

    for source_name, items in ranked_lists.items():
        w = weights.get(source_name, 1.0)
        for idx, item in enumerate(items, start=1):
            rank = item.rank if item.rank > 0 else idx
            cid = item.chunk.id
            chunks_by_id[cid] = item.chunk
            scores[cid] = scores.get(cid, 0.0) + w / (k + rank)
            ranks_trace.setdefault(cid, {})[source_name] = rank

    ordered = sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))
    results: list[RetrievedItem] = []
    for final_rank, (cid, rrf_score) in enumerate(ordered[:top_k], start=1):
        results.append(
            RetrievedItem(
                chunk=chunks_by_id[cid],
                score=round(rrf_score, 5),
                rank=final_rank,
                trace={"retriever": "rrf", "source_ranks": ranks_trace[cid]},
            )
        )
    return results
