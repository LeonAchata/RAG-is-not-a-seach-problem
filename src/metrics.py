"""Retrieval evaluation metrics (Slide 20: Recall@K, Precision@K, MRR, nDCG@K)."""

from __future__ import annotations

import math
from typing import Sequence


def recall_at_k(retrieved_ids: Sequence[str], relevant_ids: Sequence[str], k: int) -> float:
    """Fraction of all relevant documents found inside the top-K results."""
    if not relevant_ids:
        return 0.0
    rel = set(relevant_ids)
    hits = sum(1 for doc_id in retrieved_ids[:k] if doc_id in rel)
    return hits / len(rel)


def precision_at_k(retrieved_ids: Sequence[str], relevant_ids: Sequence[str], k: int) -> float:
    """Fraction of top-K retrieved documents that are actually relevant."""
    if k <= 0:
        return 0.0
    rel = set(relevant_ids)
    top = retrieved_ids[:k]
    if not top:
        return 0.0
    hits = sum(1 for doc_id in top if doc_id in rel)
    return hits / len(top)


def reciprocal_rank(retrieved_ids: Sequence[str], relevant_ids: Sequence[str]) -> float:
    """1 / rank of the first relevant document (0 if not found)."""
    rel = set(relevant_ids)
    for rank, doc_id in enumerate(retrieved_ids, start=1):
        if doc_id in rel:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved_ids: Sequence[str], relevant_ids: Sequence[str], k: int) -> float:
    """Normalized Discounted Cumulative Gain at K with binary relevance."""
    rel = set(relevant_ids)
    if not rel or k <= 0:
        return 0.0

    dcg = 0.0
    for idx, doc_id in enumerate(retrieved_ids[:k], start=1):
        if doc_id in rel:
            dcg += 1.0 / math.log2(idx + 1)

    ideal_hits = min(len(rel), k)
    idcg = sum(1.0 / math.log2(idx + 1) for idx in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0
