<p align="center">
  <img src="./assets/hero-banner.svg" alt="RAG Is Not a Search Problem — LLMday Montevideo Q4 2026" width="100%" />
</p>

<p align="center">
  <a href="./slides/RAG-Is-Not-a-Search-Problem.html"><img src="https://img.shields.io/badge/Slides-25_Interactive_HTML-f5b83d?style=for-the-badge&logoColor=0f1218&labelColor=0f1218" alt="Slides" /></a>
  <a href="./dataset/manuals_corpus.json"><img src="https://img.shields.io/badge/Dataset-40_Chunks_%C2%B7_15_Queries-38bdf8?style=for-the-badge&labelColor=0f1218" alt="Dataset" /></a>
  <a href="./benchmark.py"><img src="https://img.shields.io/badge/Pipelines-6_Evaluated-34d399?style=for-the-badge&labelColor=0f1218" alt="Pipelines" /></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.10%2B_(Zero_Deps)-ece8df?style=for-the-badge&logo=python&logoColor=f5b83d&labelColor=0f1218" alt="Python 3.10+" /></a>
  <a href="./LICENSE"><img src="https://img.shields.io/badge/License-MIT-a3acb8?style=for-the-badge&labelColor=0f1218" alt="MIT License" /></a>
</p>

<p align="center">
  <strong>Official companion repository for the talk <em>"RAG Is Not a Search Problem"</em></strong><br/>
  <strong>LLMday Montevideo · Q4 2026</strong> — Demo code, technical manuals dataset, reproducible 6-pipeline benchmark, and full interactive slides.
</p>

<p align="center">
  <a href="#-quick-navigation">Demo, Dataset &amp; Slides</a> &nbsp;·&nbsp;
  <a href="#-the-opening-failure-case">The AD620-X Failure</a> &nbsp;·&nbsp;
  <a href="#-the-evolution-of-retrieval">Evolution of Retrieval</a> &nbsp;·&nbsp;
  <a href="#-benchmark-results-six-pipelines">Benchmark Results</a> &nbsp;·&nbsp;
  <a href="#-30-second-quickstart">Run Locally</a> &nbsp;·&nbsp;
  <a href="#-references">References</a>
</p>

---

> [!IMPORTANT]
> ### Core Thesis
> **RAG isn't about finding similar chunks. It's about finding the right evidence.**
>
> *There is no universally best retriever. The right retrieval strategy depends on your query, corpus, domain, latency budget, cost constraints, and actual failure modes.*

---

## 📦 Quick Navigation

Everything promised on the final slide — **demo code, dataset, and slides** — lives right here:

| Resource | Path | What's Inside |
| :--- | :--- | :--- |
| **Interactive Slide Deck** | [`slides/RAG-Is-Not-a-Search-Problem.html`](./slides/RAG-Is-Not-a-Search-Problem.html) | Full 25-slide widescreen HTML deck with step builds & speaker notes ([viewing guide](./slides/README.md)) |
| **Live Demo Runner** | [`demo.py`](./demo.py) | 4-act CLI demo reproducing the opening hook (`AD620-X`), Slide 11 (`BM25` vs `Dense` vs `Hybrid`), Contextual Retrieval, and Query Decomposition |
| **6-Pipeline Benchmark** | [`benchmark.py`](./benchmark.py) | Reproducible evaluation harness measuring **Recall@3, Recall@5, MRR, nDCG@5, and p50 latency** across Pipelines A–F |
| **Technical Manuals Dataset** | [`dataset/manuals_corpus.json`](./dataset/manuals_corpus.json) & [`dataset/eval_queries.json`](./dataset/eval_queries.json) | 40 clinical/biomedical manual chunks (with Anthropic-style contextual prefixes) + 15 labeled queries across 5 failure classes ([dataset docs](./dataset/README.md)) |
| **Retrieval Engine (`src/`)** | [`src/`](./src/) | Modular Python implementations of [Okapi BM25](./src/bm25.py), [Dense](./src/dense.py), [RRF Fusion](./src/fusion.py), [Cross-Encoder Reranker](./src/reranker.py), [Adaptive Query Planner](./src/adaptive.py), and [Metrics](./src/metrics.py) |

---

## 🔍 The Opening Failure Case

Ask a standard vector-RAG system over technical equipment manuals a concrete question:

> **User:** *"What is the calibration interval for model `AD620-X`?"*
>
> **LLM Answer:** *"Calibration is typically recommended every **12 months**, or according to the manufacturer's guidelines."*

It sounds fluent, reasonable, and confident. **It is also wrong.**
The service manual for `AD620-X` explicitly specifies **every 6 months** — and that manual is in the index.

Before blaming the model, swapping to a bigger LLM, or rewriting the system prompt, inspect **what the retriever actually sent to the model**:

| Rank | Retrieved Chunk (Dense Only) | Semantically About Calibration? | Contains the Answer for `AD620-X`? |
| :---: | :--- | :---: | :---: |
| `#1` | *AD620 Series Field Calibration Kit Instructions* | ✅ Yes | ❌ No |
| `#2` | *AD620 Series Product Overview (standard AD620: 12 months)* | ✅ Yes | ❌ Wrong model |
| `#3` | *AD622 Calibration Procedure & Schedule (18 months)* | ✅ Yes | ❌ Wrong model |
| `#4` | *Clinical Engineering Calibration Best Practices (typically 12 months)* | ✅ Yes | ❌ Generic prose |

**The LLM didn't hallucinate — it reasoned faithfully over the wrong evidence.**

```text
Similarity  ≠  Relevance  ≠  Usefulness for Generation
```

- **Search** asks: *"Find documents matching my query."*
- **Retrieval for RAG** asks: *"Find the exact evidence the model needs to answer this question correctly."*

---

## 🧭 The Evolution of Retrieval

<p align="center">
  <img src="./assets/retrieval-evolution.svg" alt="The 7-Stage Evolution of Modern RAG Retrieval" width="100%" />
</p>

### Two Complementary Signals

| Signal | Question It Answers | Superpowers | Blind Spot |
| :--- | :--- | :--- | :--- |
| **BM25 (Sparse / Lexical)** | *"What did you **say**?"* | Exact model numbers (`AD620-X`), fault codes (`TS-999`, `E-402`), standards (`IEC 60601-1`), rare tokens — cheap, fast & explainable | Paraphrases (*"won't start after overheating"* vs *"boot inhibition after thermal event"*) |
| **Dense (Semantic Vectors)** | *"What did you **mean**?"* | Synonyms, natural-language symptoms, conceptual similarity across different wording | Compresses exact identifiers (`AD620-X`, `AD620`, `AD622`) into adjacent neighborhoods |

Combining them with **Reciprocal Rank Fusion (RRF)** requires zero brittle score calibration between BM25 and cosine similarity:

$$\text{RRF}(d) = \sum_{i \in \{\text{BM25},\,\text{Dense}\}} \frac{1}{k + \text{rank}_i(d)} \qquad (k = 60)$$

---

## 🏗️ A Design Space — Not "The One True Architecture"

The diagram below puts every technique from the talk in one view. **Solid nodes** represent the baseline; **dashed nodes** are optional hypotheses you only add when your evaluation proves they fix an actual failure mode.

```mermaid
flowchart TD
    Q([User Query]) --> QU[Query Understanding &amp; Planner<br/><i>rewrite · decompose · extract metadata</i>]
    QU --> RT{Adaptive Router}

    RT -->|Exact ID| BM25[BM25 / Sparse Index]
    RT -->|Semantic| DENSE[Dense Vector Index]
    RT -->|Mixed / Multi-Hop| BOTH[Parallel Sub-Queries +<br/>Metadata Filters]
    RT -->|Live / Relational| TOOLS[SQL · Graph · APIs]

    BM25 --> FUSE[Reciprocal Rank Fusion]
    DENSE --> FUSE
    BOTH --> FUSE
    TOOLS --> CTX

    FUSE --> RERANK[Cross-Encoder Reranker<br/><i>retrieve broadly, rerank carefully</i>]
    RERANK --> CTX[Context Construction<br/><i>contextualized chunks + citations</i>]
    CTX --> LLM[LLM Synthesis]
    LLM --> ANS([Grounded Answer])

    ANS -.-> EVAL[3-Layer Evaluation<br/>Retrieval · Generation · System]
    EVAL -.->|Measure before keeping| QU

    style Q fill:#1b2230,stroke:#f5b83d,color:#ece8df
    style ANS fill:#132920,stroke:#34d399,color:#ece8df
    style EVAL fill:#132920,stroke:#34d399,color:#ece8df
    style LLM fill:#1b2230,stroke:#ece8df,color:#ece8df
    style CTX fill:#1b2230,stroke:#ece8df,color:#ece8df
    style QU fill:#171d28,stroke:#a3acb8,stroke-dasharray: 5 5,color:#ece8df
    style RT fill:#171d28,stroke:#f5b83d,stroke-dasharray: 5 5,color:#ece8df
    style RERANK fill:#171d28,stroke:#a3acb8,stroke-dasharray: 5 5,color:#ece8df
    style TOOLS fill:#171d28,stroke:#c084fc,stroke-dasharray: 5 5,color:#ece8df
```

> [!TIP]
> **Complexity has to earn its place.**
> Don't add an agent because agents are fashionable. Don't add a reranker because rerankers are fashionable. Don't even add hybrid search blindly — **measure whether the extra complexity fixes your actual failure mode.**

---

## 📊 Benchmark Results: Six Pipelines

Measured directly on [`dataset/manuals_corpus.json`](./dataset/manuals_corpus.json) (40 chunks) and [`dataset/eval_queries.json`](./dataset/eval_queries.json) (15 queries across 5 failure classes) via `python benchmark.py --markdown` (`backend=local`, zero external APIs):

### Overall Retrieval Metrics

| Pipeline | Recall@3 | Recall@5 | MRR | nDCG@5 | p50 Latency | Relative Cost |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **A — Dense only** | 70.0% | 78.3% | 0.660 | 0.677 | 0.15 ms | Low |
| **B — BM25 only** | 66.7% | 75.0% | 0.697 | 0.705 | 0.03 ms | Very Low |
| **C — Hybrid (BM25 + Dense)** | 80.0% | 83.3% | 0.639 | 0.690 | 0.21 ms | Low+ |
| **D — Hybrid + Reranker** | 86.7% | 90.0% | 0.817 | 0.839 | 1.54 ms | Medium |
| **E — Contextual Hybrid + Reranker** | 93.3% | 96.7% | 0.950 | 0.955 | 1.92 ms | Medium+ |
| **F — Adaptive / Query-Aware** | **98.3%** | **100.0%** | **1.000** | **1.000** | 1.49 ms | High |

### Recall Breakdown by Failure Class

Watch **exactly which failure mode** each architectural step resolves:

| Pipeline | Exact ID | Paraphrase | Mixed | Orphaned | Multi-Hop | Key Engineering Lesson |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **A — Dense only** | 25% | **100%** | 100% | 75% | 50% | Great on paraphrases; blurs `AD620-X` & `TS-999` |
| **B — BM25 only** | **100%** | 50% | 100% | 50% | 0% | Nails exact tokens at 5× lower latency; beats Dense on MRR |
| **C — Hybrid (RRF)** | **100%** | 75% | 100% | 75% | 25% | Broadens recall (+10–13 pts) by fusing complementary signals |
| **D — Hybrid + Reranker** | **100%** | **100%** | 100% | 75% | 25% | Precision jumps sharply (MRR `0.639 → 0.817`) |
| **E — Contextual + Rerank** | **100%** | **100%** | 100% | **100%** | 25% | Prepending document context rescues orphaned chunks (`ACME`, `FSA-2024-11`) |
| **F — Adaptive / Query-Aware** | **100%** | **100%** | 100% | **100%** | **100%** | Query decomposition + metadata filtering solves MRI vs CT post-2024 comparison |

> [!NOTE]
> These metrics are reproducible measurements on the included 40-chunk synthetic technical manuals benchmark (`--backend local`). You can also re-run the entire suite using real Hugging Face neural models (`BAAI/bge-small-en-v1.5` + `cross-encoder/ms-marco-MiniLM-L-6-v2`) with `--backend st`!

---

## ⚡ 30-Second Quickstart

No GPU, no API keys, and **zero mandatory dependencies** required to run the live demo and benchmark!

### 1. Clone the repository

```bash
git clone https://github.com/LeonAchata/RAG-is-not-a-seach-problem.git
cd RAG-is-not-a-seach-problem
```

### 2. Run the 4-Act Live Demo

```bash
python demo.py
```

Run a single act on stage:

```bash
python demo.py --act 1   # Act 1: AD620-X opening hook (Dense vs Hybrid RRF)
python demo.py --act 2   # Act 2: Slide 11 — BM25 vs Dense vs Hybrid on Queries A, B, C
python demo.py --act 3   # Act 3: Orphaned chunks vs Contextual Retrieval
python demo.py --act 4   # Act 4: Multi-hop Query Decomposition (MRI vs CT post-2024)
```

### 3. Reproduce the 6-Pipeline Benchmark

```bash
python benchmark.py
python benchmark.py --markdown   # Export clean Markdown tables
```

### 4. (Optional) Run with Hugging Face `sentence-transformers`

Want to benchmark real neural bi-encoders & cross-encoders on the same dataset?

```bash
pip install -r requirements.txt
python demo.py --backend st
python benchmark.py --backend st
```

<details>
<summary><strong>Preview sample output of <code>python demo.py --act 4</code></strong></summary>

```text
==============================================================================
ACT 4 — QUERY DECOMPOSITION & ADAPTIVE RETRIEVAL (Slides 16–17)
One multi-part temporal question becomes 4 targeted retrieval tasks with metadata filters.
==============================================================================

  Query: Compare the maintenance requirements for MRI systems and CT scanners,
         and tell me which requirements changed after 2024.
  Detected Type: multi_hop_comparison
  Rationale:     Multi-entity temporal comparison detected -> decompose into 4
                 device/revision sub-queries with metadata filtering.

  Decomposed Sub-Tasks:
    1. "MRI preventive maintenance requirements 2023 baseline"  [device=MRI, year=2023]
    2. "MRI preventive maintenance changes 2025 post-2024 update"  [device=MRI, year=2025]
    3. "CT scanner preventive maintenance requirements 2023 baseline"  [device=CT, year=2023]
    4. "CT scanner preventive maintenance changes 2025 post-2024 update"  [device=CT, year=2025]

  Top-4 Retrieved Evidence Chunks:
    #1 [CT | 2023] TomoPro 128 CT Scanner Maintenance Manual (2023 Rev)
    #2 [CT | 2025] TomoPro 128 CT Scanner Maintenance Manual (2025 Rev)
    #3 [MRI | 2023] MagnaScan 3T MRI System Maintenance Manual (2023 Rev)
    #4 [MRI | 2025] MagnaScan 3T MRI System Maintenance Manual (2025 Rev)
```

</details>

---

## 🧠 Six Questions to Ask Before Blaming the LLM

Next time your RAG system gives a bad answer, walk through this checklist before swapping models:

1. **Is the problem really the LLM?** — *Often, no.*
2. **Is vector search enough?** — *Often, no.*
3. **Is hybrid search always better?** — *Not necessarily.*
4. **Is reranking always better?** — *Not necessarily — domain & task mismatch can hurt precision.*
5. **Are agents always better?** — *Definitely not automatically — latency, cost, and nondeterminism add up fast.*
6. **So what actually matters?** — **Evidence quality + retrieval strategy + 3-layer evaluation.**

---

## 📁 Repository Structure

```text
RAG-is-not-a-seach-problem/
├── assets/
│   ├── hero-banner.svg                    # Custom dark-mode SVG hero banner
│   ├── retrieval-evolution.svg            # 7-stage retrieval evolution diagram
│   ├── repo-qr.svg / repo-qr.png          # Scannable QR code used on Slide 25
├── dataset/
│   ├── manuals_corpus.json                # 40 technical/biomedical chunks + contextual prefixes
│   ├── eval_queries.json                  # 15 labeled queries across 5 failure modes
│   └── README.md                          # Dataset schema & failure taxonomy
├── slides/
│   ├── RAG-Is-Not-a-Search-Problem.html   # Full 25-slide interactive deck
│   └── README.md                          # Presentation & PDF export guide
├── src/
│   ├── corpus.py                          # Typed dataclasses & JSON loaders
│   ├── bm25.py                            # Zero-dep Okapi BM25 with technical tokenizer
│   ├── dense.py                           # Dense retriever (local concept-space + sentence-transformers)
│   ├── fusion.py                          # Reciprocal Rank Fusion (k=60) with rank provenance
│   ├── reranker.py                        # Cross-encoder reranker (local + sentence-transformers)
│   ├── adaptive.py                        # Query planner, decomposition & metadata router
│   ├── metrics.py                         # Recall@K, Precision@K, MRR, nDCG@K
│   └── pipelines.py                       # Unified registry for Pipelines A through F
├── demo.py                                # 4-act interactive CLI live demo
├── benchmark.py                           # 6-pipeline evaluation harness
├── requirements.txt                       # Optional sentence-transformers stack
└── LICENSE                                # MIT License
```

---

## 📚 References & Further Reading

- **Anthropic Engineering (2024)** — [Introducing Contextual Retrieval](https://www.anthropic.com/engineering/contextual-retrieval) *(contextual embeddings + contextual BM25 + reranking)*
- **OpenAI Documentation** — [File Search & Production Hybrid Retrieval](https://help.openai.com/en/articles/10029836)
- **Cormack, Clarke & Büttcher (2009)** — *Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods* (SIGIR)
- **arXiv:2607.24663** — [Agentic Hybrid Retrieval](https://arxiv.org/abs/2607.24663)
- **arXiv:2607.26497** — [Scaling Lexical, Dense, Graph, and Agentic RAG](https://arxiv.org/abs/2607.26497)
- **arXiv:2608.03860** — [Domain Alignment & Rerankers in Scientific RAG](https://arxiv.org/abs/2608.03860)

---

## 👤 Speaker & Connect

<table>
  <tr>
    <td width="136" align="center">
      <a href="https://github.com/LeonAchata/RAG-is-not-a-seach-problem">
        <img src="./assets/repo-qr.png" alt="QR Code to Repository" width="116" />
      </a>
    </td>
    <td>
      <strong>Leon Achata</strong><br/>
      GenAI Engineer at TCS · Speaker at <strong>LLMday Montevideo Q4 2026</strong><br/><br/>
      <a href="https://www.linkedin.com/in/leonachata/">
        <img src="https://img.shields.io/badge/LinkedIn-Leon_Achata-0A66C2?style=flat-square&logo=linkedin&logoColor=white" alt="LinkedIn" />
      </a>
      &nbsp;
      <a href="https://github.com/LeonAchata">
        <img src="https://img.shields.io/badge/GitHub-LeonAchata-181717?style=flat-square&logo=github&logoColor=white" alt="GitHub" />
      </a>
      &nbsp;
      <a href="mailto:leonyemin@gmail.com">
        <img src="https://img.shields.io/badge/Email-leonyemin%40gmail.com-f5b83d?style=flat-square&logo=gmail&logoColor=0f1218" alt="Email" />
      </a>
      <br/><br/>
      <sub><em>"The LLM can only reason over the evidence you give it. So when your RAG system gives you a bad answer, don't immediately change the model."</em></sub>
    </td>
  </tr>
</table>
