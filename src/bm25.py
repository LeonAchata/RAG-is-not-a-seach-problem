"""Zero-dependency Okapi BM25 retriever tailored for technical identifiers."""

from __future__ import annotations

import math
import re
from collections import Counter

from .corpus import DocumentChunk, RetrievedItem


STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "do", "does", "for",
        "from", "how", "i", "if", "in", "is", "it", "me", "much", "need", "of",
        "on", "or", "should", "tell", "that", "the", "this", "to", "what",
        "when", "which", "why", "with", "our", "my", "we", "did",
    }
)

# Preserves hyphenated technical identifiers such as AD620-X, TS-999, E-402, IEC 60601-1, FSA-2024-11.
TOKEN_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")


def tokenize(text: str) -> list[str]:
    """Tokenize text while keeping hyphenated model numbers and fault codes intact."""
    tokens = TOKEN_RE.findall(text.lower())
    return [t for t in tokens if t not in STOPWORDS and len(t) > 1]


class BM25Retriever:
    """Transparent Okapi BM25 sparse lexical retriever.

    Strengths:
    - Exact model numbers (AD620-X, VX-400)
    - Rare fault & alarm codes (TS-999, E-402)
    - Standards & clauses (IEC 60601-1, ISO 17665)
    - Fast, cheap, and explainable
    """

    def __init__(
        self,
        chunks: list[DocumentChunk],
        *,
        use_context: bool = False,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self.chunks = chunks
        self.use_context = use_context
        self.k1 = k1
        self.b = b

        self._doc_tfs: list[Counter[str]] = []
        self._doc_lens: list[int] = []
        self._df: Counter[str] = Counter()

        for chunk in chunks:
            text = chunk.contextualized_text if use_context else chunk.text
            tokens = tokenize(text)
            tf = Counter(tokens)
            self._doc_tfs.append(tf)
            self._doc_lens.append(len(tokens))
            for term in tf:
                self._df[term] += 1

        self._n = len(chunks)
        self._avgdl = sum(self._doc_lens) / max(1, self._n)

    def _idf(self, term: str) -> float:
        df = self._df.get(term, 0)
        return math.log(1.0 + (self._n - df + 0.5) / (df + 0.5))

    def search(self, query: str, top_k: int = 10) -> list[RetrievedItem]:
        q_tokens = tokenize(query)
        scored: list[tuple[float, int, list[str]]] = []

        for idx, tf in enumerate(self._doc_tfs):
            dl = self._doc_lens[idx]
            score = 0.0
            matched: list[str] = []
            for term in q_tokens:
                freq = tf.get(term, 0)
                if freq == 0:
                    continue
                matched.append(term)
                idf = self._idf(term)
                denom = freq + self.k1 * (1.0 - self.b + self.b * dl / max(1e-9, self._avgdl))
                score += idf * (freq * (self.k1 + 1.0)) / denom
            scored.append((score, idx, matched))

        scored = [item for item in scored if item[0] > 0.0]
        scored.sort(key=lambda item: (-item[0], item[1]))
        results: list[RetrievedItem] = []
        for rank, (score, idx, matched) in enumerate(scored[:top_k], start=1):
            results.append(
                RetrievedItem(
                    chunk=self.chunks[idx],
                    score=round(score, 4),
                    rank=rank,
                    trace={"retriever": "bm25", "matched_terms": matched},
                )
            )
        return results
