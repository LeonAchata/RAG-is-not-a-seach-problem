# Dataset — Technical & Biomedical Equipment Manuals Corpus

This lightweight, self-contained evaluation corpus was designed specifically for the talk **"RAG Is Not a Search Problem"** (*LLMday Montevideo Q4 2026*).

## Why Biomedical / Technical Manuals?

Technical and clinical engineering documentation mixes natural language with:
- **Exact model identifiers** (`AD620-X` vs `AD620` vs `AD622`, `VX-400` vs `VX-300`)
- **Rare error & alarm codes** (`TS-999`, `TS-998`, `E-402`, `E-405`)
- **Regulatory standards & clauses** (`IEC 60601-1 Clause 8.7`, `ISO 17665`)
- **Paraphrased operational symptoms** (*"won't start after overheating"* vs *"boot inhibition following an elevated-temperature excursion"*)
- **Compact tabular rows & orphaned chunks** that lose document context after chunking
- **Multi-revision temporal documents** (`2023 Rev` vs `2025 Rev / Post-2024 Update`)

This makes it an ideal testbed for exposing complementary retrieval failure modes without needing a 10 GB corpus.

## Files

| File | Description | Count |
| :--- | :--- | :---: |
| [`manuals_corpus.json`](./manuals_corpus.json) | Chunked technical manuals, safety advisories, SOPs, and financial snippets with metadata (`device`, `category`, `year`) and Anthropic-style `context_prefix` annotations | **40 chunks** |
| [`eval_queries.json`](./eval_queries.json) | Ground-truth labeled queries mapped to slide examples and explicit failure categories | **15 queries** |

## Failure Taxonomy Covered

| Category | Count | Example Query | What Breaks Naive Vector RAG? |
| :--- | :---: | :--- | :--- |
| `exact_identifier` | 4 | *"What is the calibration interval for model AD620-X?"* | Dense embeddings cluster `AD620-X`, `AD620`, `AD622`, and generic calibration prose together. |
| `semantic_paraphrase` | 4 | *"What procedure should I follow when the device won't start after overheating?"* | Pure BM25 misses when the manual says *"boot inhibition"* and *"thermal event"*. |
| `mixed` | 2 | *"What is the maintenance interval for model VX-400 and what verification steps are required?"* | Needs both exact identifier matching (`VX-400`) and semantic intent matching. |
| `orphaned_chunk` | 4 | *"How much did ACME Corp's revenue grow in Q2 2023?"* | Raw chunk (`"The company grew 3%..."`) dropped the entity, metric, and date during chunking. |
| `multi_hop` | 1 | *"Compare the maintenance requirements for MRI systems and CT scanners, and tell me which requirements changed after 2024."* | Single-shot retrieval averages MRI, CT, and dates together, missing 2023 vs 2025 pairs. |

## Schema

Each entry in `manuals_corpus.json` follows:

```json
{
  "id": "doc_ad620x_table",
  "doc_id": "MAN-AD620X-2025",
  "title": "AD620-X Service Manual — Section 6.2 Maintenance Table",
  "device": "AD620-X",
  "category": "calibration",
  "year": 2025,
  "text": "Table 6-2 | Model: AD620-X | Task: Zero-offset trim & gain linearity check | Interval: Every 6 months | ...",
  "context_prefix": "This chunk is from the official AD620-X Instrumentation Amplifier Service Manual (2025)...",
  "concepts": ["calibration", "interval", "table", "ad620_family", "amplifier", "maintenance_schedule"]
}
```
