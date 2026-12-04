#!/usr/bin/env python3
"""Reproducible 6-Pipeline Retrieval Benchmark for 'RAG Is Not a Search Problem'.

Evaluates Pipelines A through F on `dataset/eval_queries.json` across:
- Recall@3, Recall@5, MRR, nDCG@5
- Per-category Recall@3 breakdown (exact_identifier, semantic_paraphrase, mixed, orphaned_chunk, multi_hop)
- Median retrieval latency (p50 ms)

Usage:
    python benchmark.py                  # Default zero-dependency local backend
    python benchmark.py --markdown       # Output copy-pasteable Markdown tables
    python benchmark.py --backend st     # Run with Hugging Face sentence-transformers
"""

from __future__ import annotations

import argparse
import statistics
import time
from collections import defaultdict

from src.corpus import load_corpus, load_queries
from src.metrics import ndcg_at_k, recall_at_k, reciprocal_rank
from src.pipelines import build_pipelines


CATEGORIES = [
    ("exact_identifier", "Exact ID"),
    ("semantic_paraphrase", "Paraphrase"),
    ("mixed", "Mixed"),
    ("orphaned_chunk", "Orphaned"),
    ("multi_hop", "Multi-Hop"),
]


def run_benchmark(backend: str = "local", markdown: bool = False) -> None:
    chunks = load_corpus()
    queries = load_queries()
    pipelines = build_pipelines(chunks, backend=backend)

    summary_rows: list[dict] = []
    category_scores: dict[str, dict[str, float]] = {}

    for pipe in pipelines:
        r3_list, r5_list, mrr_list, ndcg5_list, lat_ms = [], [], [], [], []
        cat_buckets: dict[str, list[float]] = defaultdict(list)

        for q in queries:
            t0 = time.perf_counter()
            results = pipe.search(q.query, top_k=10)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            lat_ms.append(elapsed_ms)

            retrieved_ids = [r.chunk.id for r in results]
            # For multi-hop queries with 4 relevant chunks, evaluate Recall@4 as well as Recall@5
            k_primary = max(3, len(q.relevant_ids))
            r_primary = recall_at_k(retrieved_ids, q.relevant_ids, k=k_primary)
            r3 = recall_at_k(retrieved_ids, q.relevant_ids, k=3)
            r5 = recall_at_k(retrieved_ids, q.relevant_ids, k=5)
            mrr = reciprocal_rank(retrieved_ids, q.relevant_ids)
            ndcg5 = ndcg_at_k(retrieved_ids, q.relevant_ids, k=5)

            r3_list.append(r3)
            r5_list.append(r5)
            mrr_list.append(mrr)
            ndcg5_list.append(ndcg5)
            cat_buckets[q.category].append(r_primary)

        summary_rows.append(
            {
                "code": pipe.code,
                "name": pipe.name,
                "recall3": statistics.mean(r3_list) * 100.0,
                "recall5": statistics.mean(r5_list) * 100.0,
                "mrr": statistics.mean(mrr_list),
                "ndcg5": statistics.mean(ndcg5_list),
                "p50_ms": statistics.median(lat_ms),
                "cost": pipe.relative_cost,
            }
        )
        category_scores[pipe.code] = {
            cat: statistics.mean(vals) * 100.0 for cat, vals in cat_buckets.items()
        }

    if markdown:
        print(f"### Overall Retrieval Benchmark ({len(chunks)} chunks · {len(queries)} queries · backend=`{backend}`)\n")
        print("| Pipeline | Recall@3 | Recall@5 | MRR | nDCG@5 | p50 Latency | Relative Cost |")
        print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
        for row in summary_rows:
            print(
                f"| **{row['code']} — {row['name']}** | {row['recall3']:.1f}% | {row['recall5']:.1f}% "
                f"| {row['mrr']:.3f} | {row['ndcg5']:.3f} | {row['p50_ms']:.2f} ms | {row['cost']} |"
            )

        print("\n### Recall Breakdown by Query Failure Class\n")
        header = "| Pipeline | " + " | ".join(label for _, label in CATEGORIES) + " |"
        sep = "| :--- | " + " | ".join(":---:" for _ in CATEGORIES) + " |"
        print(header)
        print(sep)
        for row in summary_rows:
            vals = " | ".join(f"{category_scores[row['code']].get(cat, 0.0):.0f}%" for cat, _ in CATEGORIES)
            print(f"| **{row['code']} — {row['name']}** | {vals} |")
        return

    print(f"\nRAG Is Not a Search Problem — 6-Pipeline Evaluation Benchmark")
    print(f"Corpus: {len(chunks)} chunks | Queries: {len(queries)} | Backend: {backend}\n")
    print(f"{'Pipeline':<34} {'R@3':>7} {'R@5':>7} {'MRR':>7} {'nDCG@5':>8} {'p50 ms':>9} {'Cost':>10}")
    print("-" * 88)
    for row in summary_rows:
        label = f"{row['code']} — {row['name']}"
        print(
            f"{label:<34} {row['recall3']:>6.1f}% {row['recall5']:>6.1f}% "
            f"{row['mrr']:>7.3f} {row['ndcg5']:>8.3f} {row['p50_ms']:>8.2f} {row['cost']:>10}"
        )

    print("\nRecall Breakdown by Query Failure Class (Recall@max(3, |relevant|)):")
    cat_hdr = "".join(f"{label:>12}" for _, label in CATEGORIES)
    print(f"{'Pipeline':<34}{cat_hdr}")
    print("-" * (34 + 12 * len(CATEGORIES)))
    for row in summary_rows:
        label = f"{row['code']} — {row['name']}"
        cells = "".join(f"{category_scores[row['code']].get(cat, 0.0):>11.0f}%" for cat, _ in CATEGORIES)
        print(f"{label:<34}{cells}")
    print()


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark all 6 RAG retrieval pipelines.")
    parser.add_argument("--backend", choices=["local", "st"], default="local", help="Embedding/reranker backend")
    parser.add_argument("--markdown", action="store_true", help="Print results as Markdown tables")
    args = parser.parse_args()
    run_benchmark(backend=args.backend, markdown=args.markdown)


if __name__ == "__main__":
    main()
