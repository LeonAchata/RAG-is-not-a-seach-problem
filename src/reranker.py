"""Second-stage Cross-Encoder reranker (retrieve broadly, rerank carefully)."""

from __future__ import annotations

import re

from .bm25 import tokenize
from .corpus import RetrievedItem
from .dense import CONCEPT_PATTERNS


ID_RE = re.compile(r"\b(?:[a-z]{1,4}-\d+[a-z0-9-]*|[a-z]+\d+[a-z0-9]*-[a-z0-9]+|\d{4,5}-\d+)\b", re.I)


class CrossEncoderReranker:
    """Precision-focused second-stage reranker.

    Supports:
    - ``local`` (default): Joint query-document interaction scorer combining exact identifier
      alignment, phrase/bigram matching, and semantic concept coverage.
    - ``st``: Hugging Face ``sentence-transformers`` CrossEncoder (``cross-encoder/ms-marco-MiniLM-L-6-v2``).
    """

    def __init__(
        self,
        *,
        use_context: bool = False,
        backend: str = "local",
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
    ) -> None:
        self.use_context = use_context
        self.backend = backend
        self.model_name = model_name

        if backend == "st":
            try:
                from sentence_transformers import CrossEncoder  # type: ignore
            except ImportError as exc:
                raise RuntimeError(
                    "sentence-transformers is not installed. Run `pip install -r requirements.txt` "
                    "or use `--backend local`."
                ) from exc
            self._model = CrossEncoder(model_name)
        else:
            self._model = None

    def _local_interaction_score(self, query: str, doc_text: str, base_rrf: float) -> float:
        q_low = query.lower()
        d_low = doc_text.lower()

        # 1. Exact technical identifier alignment (high precision boost/penalty)
        q_ids = {m.group(0).lower() for m in ID_RE.finditer(q_low)}
        id_score = 0.0
        if q_ids:
            matched_ids = sum(1 for ident in q_ids if ident in d_low)
            id_score = 2.8 * (matched_ids / len(q_ids)) - 0.9 * ((len(q_ids) - matched_ids) / len(q_ids))

        # 2. Token & bigram overlap
        q_toks = tokenize(q_low)
        d_toks = set(tokenize(d_low))
        tok_cov = sum(1 for t in q_toks if t in d_toks) / max(1, len(q_toks))

        q_bigrams = {f"{a} {b}" for a, b in zip(q_toks, q_toks[1:])}
        bigram_hits = sum(1 for bg in q_bigrams if bg in d_low) / max(1, len(q_bigrams)) if q_bigrams else 0.0

        # 3. Joint concept coverage (how well the chunk actually addresses every concept in the query)
        q_concepts = {
            name for name, triggers in CONCEPT_PATTERNS.items()
            if any(trig in q_low for trig in triggers)
        }
        d_concepts = {
            name for name, triggers in CONCEPT_PATTERNS.items()
            if any(trig in d_low for trig in triggers)
        }
        concept_cov = (
            len(q_concepts & d_concepts) / max(1, len(q_concepts))
            if q_concepts
            else 0.0
        )

        # Combine joint cross-interaction features with first-stage prior
        return round(
            id_score + 1.55 * concept_cov + 0.95 * tok_cov + 0.65 * bigram_hits + 10.0 * base_rrf,
            4,
        )

    def rerank(self, query: str, candidates: list[RetrievedItem], top_k: int = 10) -> list[RetrievedItem]:
        if not candidates:
            return []

        if self.backend == "st" and self._model is not None:
            pairs = [
                (query, item.chunk.contextualized_text if self.use_context else item.chunk.text)
                for item in candidates
            ]
            raw_scores = self._model.predict(pairs)
            rescored = [
                (float(score), item)
                for score, item in zip(raw_scores, candidates)
            ]
        else:
            rescored = [
                (
                    self._local_interaction_score(
                        query,
                        item.chunk.contextualized_text if self.use_context else item.chunk.text,
                        item.score,
                    ),
                    item,
                )
                for item in candidates
            ]

        rescored.sort(key=lambda pair: (-pair[0], pair[1].rank))
        out: list[RetrievedItem] = []
        for rank, (score, item) in enumerate(rescored[:top_k], start=1):
            out.append(
                RetrievedItem(
                    chunk=item.chunk,
                    score=round(score, 4),
                    rank=rank,
                    trace={
                        "retriever": f"reranker:{self.backend}",
                        "prior_rank": item.rank,
                        "prior_trace": item.trace,
                    },
                )
            )
        return out
