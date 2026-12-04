#!/usr/bin/env python3
"""Live Demo Runner for 'RAG Is Not a Search Problem' (LLMday Montevideo Q4 2026).

Usage:
    python demo.py                 # Run all 4 demo acts (zero dependencies)
    python demo.py --act 1         # Run only Act 1 (AD620-X opening hook)
    python demo.py --backend st    # Use real Hugging Face sentence-transformers models
"""

from __future__ import annotations

import argparse
import sys

from src.adaptive import AdaptiveRetriever
from src.corpus import load_corpus
from src.pipelines import build_pipelines


# ANSI styling (gracefully degrades if redirected)
USE_COLOR = sys.stdout.isatty()
GOLD = "\033[33;1m" if USE_COLOR else ""
CYAN = "\033[36;1m" if USE_COLOR else ""
GREEN = "\033[32;1m" if USE_COLOR else ""
RED = "\033[31;1m" if USE_COLOR else ""
DIM = "\033[2m" if USE_COLOR else ""
BOLD = "\033[1m" if USE_COLOR else ""
RESET = "\033[0m" if USE_COLOR else ""


def header(title: str, subtitle: str) -> None:
    line = "=" * 78
    print(f"\n{GOLD}{line}{RESET}")
    print(f"{BOLD}{title}{RESET}")
    print(f"{DIM}{subtitle}{RESET}")
    print(f"{GOLD}{line}{RESET}")


def find_rank(results, target_id: str) -> int | None:
    for item in results:
        if item.chunk.id == target_id:
            return item.rank
    return None


def act_1_opening_hook(pipelines: dict) -> None:
    header(
        "ACT 1 — THE OPENING HOOK (Slides 2–3): 'The answer was never retrieved'",
        "Query: What is the calibration interval for model AD620-X?  |  Ground truth: Every 6 months (doc_ad620x_table)",
    )
    query = "What is the calibration interval for model AD620-X?"
    target = "doc_ad620x_table"

    dense_all = pipelines["A"].search(query, top_k=40)
    print(f"\n{CYAN}[Pipeline A — Dense Only] Top-4 chunks sent to the LLM:{RESET}")
    for item in dense_all[:4]:
        tag = f"{GREEN}MATCH{RESET}" if item.chunk.id == target else f"{RED}DISTRACTOR{RESET}"
        print(f"  #{item.rank} (score={item.score:.3f}) [{tag}] {item.chunk.title}")
        print(f"      {DIM}{item.chunk.text[:115]}...{RESET}")

    actual_rank = find_rank(dense_all, target)
    print(f"\n  -> Ground truth ({target}) landed at {RED}Rank #{actual_rank}{RESET} under Dense-only retrieval!")

    hybrid_top = pipelines["C"].search(query, top_k=5)
    print(f"\n{CYAN}[Pipeline C — Hybrid (BM25 + Dense + RRF)] Top-3 chunks:{RESET}")
    for item in hybrid_top[:3]:
        tag = f"{GREEN}MATCH{RESET}" if item.chunk.id == target else f"{DIM}other{RESET}"
        ranks = item.trace.get("source_ranks", {})
        print(f"  #{item.rank} (rrf={item.score:.4f}, ranks={ranks}) [{tag}] {item.chunk.title}")


def act_2_three_retrievers(pipelines: dict) -> None:
    header(
        "ACT 2 — SAME CORPUS, THREE RETRIEVERS (Slide 11)",
        "Comparing BM25 vs Dense vs Hybrid+Rerank on Exact ID, Paraphrase, and Mixed queries (Found = Top-3).",
    )
    cases = [
        ("A — Exact ID", "What does error TS-999 mean?", "doc_err_ts999"),
        ("B — Paraphrase", "What procedure should I follow when the device won't start after overheating?", "doc_thermal_boot_recovery"),
        ("C — Mixed", "What is the maintenance interval for model VX-400 and what verification steps are required?", "doc_vx400_maint_proc"),
    ]

    print(f"\n  {'Query Class':<16} {'BM25 (B)':<16} {'Dense (A)':<16} {'Hybrid+Rerank (D)':<18}")
    print(f"  {'-'*16} {'-'*16} {'-'*16} {'-'*18}")
    for label, query, target in cases:
        statuses = []
        for code in ("B", "A", "D"):
            res = pipelines[code].search(query, top_k=40)
            rank = find_rank(res, target)
            if rank is not None and rank <= 3:
                statuses.append(f"{GREEN}Found (#{rank}){RESET:<6}")
            elif rank is not None and rank <= 10:
                statuses.append(f"{GOLD}Partial (#{rank}){RESET:<4}")
            else:
                tag = f"Missed (#{rank})" if rank is not None else "Missed (none)"
                statuses.append(f"{RED}{tag}{RESET}")
        print(f"  {label:<16} {statuses[0]:<16} {statuses[1]:<16} {statuses[2]:<18}")


def act_3_contextual_retrieval(pipelines: dict) -> None:
    header(
        "ACT 3 — THE ORPHANED CHUNK (Slides 12–13): Contextual Retrieval",
        "When chunking strips the entity, metric, or document title, raw retrievers go blind.",
    )
    cases = [
        ("How much did ACME Corp's revenue grow in Q2 2023?", "doc_orphan_acme_rev"),
        ("What did Field Safety Advisory FSA-2024-11 change for the CardioPulse M8 oxygen sensor?", "doc_orphan_cardiopulse"),
    ]
    for query, target in cases:
        raw_res = pipelines["D"].search(query, top_k=20)
        ctx_res = pipelines["E"].search(query, top_k=20)
        raw_rank = find_rank(raw_res, target)
        ctx_rank = find_rank(ctx_res, target)
        print(f"\n  Query: {BOLD}{query}{RESET}")
        print(f"    Hybrid + Reranker (raw chunks)        -> Rank: {RED}#{raw_rank if raw_rank else '>20 (Missed)'}{RESET}")
        print(f"    Contextual Hybrid + Reranker (Pipe E) -> Rank: {GREEN}#{ctx_rank}{RESET}")


def act_4_adaptive_decomposition(chunks, backend: str) -> None:
    header(
        "ACT 4 — QUERY DECOMPOSITION & ADAPTIVE RETRIEVAL (Slides 16–17)",
        "One multi-part temporal question becomes 4 targeted retrieval tasks with metadata filters.",
    )
    query = "Compare the maintenance requirements for MRI systems and CT scanners, and tell me which requirements changed after 2024."
    adaptive = AdaptiveRetriever(chunks, backend=backend)
    plan, results = adaptive.search_with_plan(query, top_k=5)

    print(f"\n  Query: {BOLD}{query}{RESET}")
    print(f"  Detected Type: {CYAN}{plan.query_type}{RESET}")
    print(f"  Rationale:     {DIM}{plan.rationale}{RESET}")
    print(f"\n  Decomposed Sub-Tasks:")
    for idx, task in enumerate(plan.sub_tasks, start=1):
        print(f"    {idx}. \"{task.sub_query}\"  [device={task.device_filter}, year={task.year_filter}]")

    print(f"\n  Top-4 Retrieved Evidence Chunks:")
    for item in results[:4]:
        print(f"    #{item.rank} [{item.chunk.device} | {item.chunk.year}] {item.chunk.title}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Live Demo for 'RAG Is Not a Search Problem'")
    parser.add_argument("--act", type=int, choices=[1, 2, 3, 4], help="Run a specific demo act (1-4)")
    parser.add_argument("--backend", choices=["local", "st"], default="local", help="Embedding/reranker backend")
    args = parser.parse_args()

    chunks = load_corpus()
    pipelines = {p.code: p for p in build_pipelines(chunks, backend=args.backend)}

    acts = [args.act] if args.act else [1, 2, 3, 4]
    if 1 in acts:
        act_1_opening_hook(pipelines)
    if 2 in acts:
        act_2_three_retrievers(pipelines)
    if 3 in acts:
        act_3_contextual_retrieval(pipelines)
    if 4 in acts:
        act_4_adaptive_decomposition(chunks, args.backend)

    print(f"\n{GOLD}Takeaway:{RESET} RAG isn't about finding similar chunks. It's about finding the right evidence.\n")


if __name__ == "__main__":
    main()
