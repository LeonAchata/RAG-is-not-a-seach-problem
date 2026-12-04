"""Dense semantic retriever with optional sentence-transformers and zero-dep offline mode."""

from __future__ import annotations

import math
import re
from collections import Counter

from .corpus import DocumentChunk, RetrievedItem


# Domain concept lexicon for zero-dependency offline semantic embeddings.
# Maps natural-language paraphrases & clinical terminology into shared semantic concepts,
# while mirroring real bi-encoder behavior where rare exact identifiers collapse into
# shared family/category neighborhoods (e.g., AD620-X / AD620 / AD622 -> ad620_family).
CONCEPT_PATTERNS: dict[str, tuple[str, ...]] = {
    "calibration": ("calibrat", "recalibrat", "nist-traceable", "calibration sticker", "calibration cycle"),
    "interval": ("interval", "often", "schedule", "cycle", "months", "days", "quarterly", "annual", "weekly", "bi-weekly"),
    "amplifier": ("amplifier", "amplification", "gain", "differential", "front-end", "signal conditioning"),
    "ad620_family": ("ad620", "ad622", "cal-620"),
    "maintenance_schedule": ("maintenance", "preventive", "service", "inspection", "schedule", "verification"),
    "procedure": ("procedure", "steps", "how do i", "what do i do", "protocol", "sequence", "required", "clear"),
    "error_code": ("error", "fault", "alarm", "code", "ts-", "e-4"),
    "troubleshooting": ("troubleshoot", "fault", "alarm", "failure", "issue", "clear", "recovery", "warning"),
    "overheating": ("overheat", "thermal", "temperature", "heatsink", "hot", "cooling", "cooling fan"),
    "wont_start": ("won't start", "wont start", "fail to start", "boot inhibition", "power-on failure", "cold-boot", "power on", "not starting"),
    "recovery_procedure": ("recovery", "cool", "fuse", "standby", "unobstructed", "louvers", "passive"),
    "vx400": ("vx-400", "vx-300", "vx400", "manifold", "flow transducer", "dielectric"),
    "iec_60601": ("iec", "60601", "earth leakage", "single fault", "clause"),
    "leakage_current": ("leakage", "current", "applied part", "type cf", "patient leakage", "µa", "ma"),
    "mri": ("mri", "magnascan", "helium", "cryogen", "phantom", "rf cage", "quench"),
    "ct": ("ct", "tomopro", "x-ray", "gantry", "slip-ring", "dlp", "ctdivol", "ring artifact"),
    "post_2024_change": ("after 2024", "post-2024", "2025", "changed", "update", "revision"),
    "ecg_drift": ("ecg", "heart monitor", "waveform", "baseline wander", "drifting", "wavy", "electrode", "impedance"),
    "spo2": ("spo2", "oxygen saturation", "oximetry", "cold hands", "cold extremities", "vasoconstriction", "perfusion", "drop out"),
    "battery": ("battery", "batteries", "pack", "charge", "runtime", "retire", "decommission", "lithium"),
    "desiccant": ("desiccant", "cartridge", "moisture", "amber", "magenta"),
    "ventilator": ("ventilator", "ventcare", "v500", "pneumatic"),
    "cardiopulse": ("cardiopulse", "fsa-2024", "oxygen sensor", "advisory"),
    "defibguard": ("defibguard", "defibrillator", "type cf", "cardiac floating"),
    "acme_revenue": ("acme", "revenue", "q2 2023", "financial"),
    "gain_formula": ("resistor", "formula", "amplification factor", "pinout", "pins 1 and 8"),
    "occlusion": ("occlusion", "kinks", "iv tubing", "infusion", "psi"),
}

WORD_RE = re.compile(r"[a-z]+")


def _cosine(a: dict[str, float], b: dict[str, float]) -> float:
    if not a or not b:
        return 0.0
    dot = sum(v * b.get(k, 0.0) for k, v in a.items())
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


class DenseRetriever:
    """Dense semantic retriever.

    Supports two backends:
    - ``local`` (default): Zero-dependency semantic concept-space embeddings for instant offline demos.
    - ``st``: Real Hugging Face ``sentence-transformers`` bi-encoder (``BAAI/bge-small-en-v1.5``).
    """

    def __init__(
        self,
        chunks: list[DocumentChunk],
        *,
        use_context: bool = False,
        backend: str = "local",
        model_name: str = "BAAI/bge-small-en-v1.5",
    ) -> None:
        self.chunks = chunks
        self.use_context = use_context
        self.backend = backend
        self.model_name = model_name

        self._texts = [
            chunk.contextualized_text if use_context else chunk.text
            for chunk in chunks
        ]

        if backend == "st":
            try:
                from sentence_transformers import SentenceTransformer  # type: ignore
                import numpy as np  # type: ignore
            except ImportError as exc:
                raise RuntimeError(
                    "sentence-transformers is not installed. Run `pip install -r requirements.txt` "
                    "or use `--backend local`."
                ) from exc

            self._np = np
            self._model = SentenceTransformer(model_name)
            self._doc_matrix = self._model.encode(self._texts, normalize_embeddings=True)
            self._doc_vecs: list[dict[str, float]] = []
        else:
            self._model = None
            self._doc_matrix = None
            self._doc_vecs = [self._encode_local(text, chunk) for text, chunk in zip(self._texts, chunks)]

    def _encode_local(self, text: str, chunk: DocumentChunk | None = None) -> dict[str, float]:
        low = text.lower()
        vec: dict[str, float] = {}

        # Semantic concept projection (bridges paraphrases & synonyms)
        for concept, triggers in CONCEPT_PATTERNS.items():
            hits = sum(1 for trig in triggers if trig in low)
            if hits > 0:
                vec[f"c:{concept}"] = 1.6 + 0.35 * min(hits, 4)

        # Light prose-word smoothing (dense bi-encoders favor richer natural-language prose
        # over compact terse tables when query & chunk share topical vocabulary).
        words = WORD_RE.findall(low)
        counts = Counter(w for w in words if len(w) > 3)
        for word, freq in counts.items():
            vec[f"w:{word}"] = 0.28 * (1.0 + math.log(freq))

        # Subtle prose density signal for natural-language chunks vs terse pipe-delimited rows
        if chunk is not None and "|" not in text and len(words) >= 24:
            vec["style:prose"] = 0.25
        elif chunk is None:
            vec["style:prose"] = 0.25

        return vec

    def search(self, query: str, top_k: int = 10) -> list[RetrievedItem]:
        if self.backend == "st" and self._model is not None:
            q_vec = self._model.encode([query], normalize_embeddings=True)[0]
            scores = self._doc_matrix @ q_vec
            ranked_indices = sorted(range(len(self.chunks)), key=lambda i: float(-scores[i]))
            return [
                RetrievedItem(
                    chunk=self.chunks[idx],
                    score=round(float(scores[idx]), 4),
                    rank=rank,
                    trace={"retriever": f"dense:{self.model_name}"},
                )
                for rank, idx in enumerate(ranked_indices[:top_k], start=1)
            ]

        q_vec = self._encode_local(query)
        scored = [
            (_cosine(q_vec, doc_vec), idx)
            for idx, doc_vec in enumerate(self._doc_vecs)
        ]
        scored.sort(key=lambda item: (-item[0], item[1]))
        return [
            RetrievedItem(
                chunk=self.chunks[idx],
                score=round(score, 4),
                rank=rank,
                trace={"retriever": "dense:local"},
            )
            for rank, (score, idx) in enumerate(scored[:top_k], start=1)
        ]
