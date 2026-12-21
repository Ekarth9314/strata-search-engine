"""Rank fusion (RRF & linear hybrid) plus optional Cross-Encoder reranking."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple


@dataclass
class FusedCandidate:
    """Merged ranking candidate with full score provenance."""

    doc_id: int
    final_score: float
    bm25_score: float = 0.0
    bm25_rank: Optional[int] = None
    vector_score: float = 0.0
    vector_rank: Optional[int] = None
    rrf_score: float = 0.0
    rerank_score: Optional[float] = None


def reciprocal_rank_fusion(
    bm25_results: List[Tuple[int, float]],
    vector_results: List[Tuple[int, float]],
    k: int = 60,
    bm25_weight: float = 1.0,
    vector_weight: float = 1.0,
) -> List[FusedCandidate]:
    """Combine lexical and semantic rankings using Reciprocal Rank Fusion (RRF).

    ``RRF(d) = sum_r w_r / (k + rank_r(d))``
    """
    candidates: Dict[int, FusedCandidate] = {}

    for rank, (doc_id, score) in enumerate(bm25_results, start=1):
        cand = candidates.get(doc_id)
        if cand is None:
            cand = FusedCandidate(doc_id=doc_id, final_score=0.0)
            candidates[doc_id] = cand
        cand.bm25_score = score
        cand.bm25_rank = rank
        rrf_part = bm25_weight / (k + rank)
        cand.rrf_score += rrf_part
        cand.final_score += rrf_part

    for rank, (doc_id, score) in enumerate(vector_results, start=1):
        cand = candidates.get(doc_id)
        if cand is None:
            cand = FusedCandidate(doc_id=doc_id, final_score=0.0)
            candidates[doc_id] = cand
        cand.vector_score = score
        cand.vector_rank = rank
        rrf_part = vector_weight / (k + rank)
        cand.rrf_score += rrf_part
        cand.final_score += rrf_part

    ranked = list(candidates.values())
    ranked.sort(key=lambda c: c.final_score, reverse=True)
    return ranked


def linear_score_fusion(
    bm25_results: List[Tuple[int, float]],
    vector_results: List[Tuple[int, float]],
    alpha: float = 0.55,
) -> List[FusedCandidate]:
    """Min-max normalize BM25 and cosine scores then compute ``alpha*bm25 + (1-alpha)*vec``."""
    bm25_max = max((s for _, s in bm25_results), default=1.0) or 1.0
    vec_max = max((s for _, s in vector_results), default=1.0) or 1.0

    candidates: Dict[int, FusedCandidate] = {}
    for rank, (doc_id, score) in enumerate(bm25_results, start=1):
        cand = FusedCandidate(
            doc_id=doc_id,
            final_score=alpha * (score / bm25_max),
            bm25_score=score,
            bm25_rank=rank,
        )
        candidates[doc_id] = cand

    for rank, (doc_id, score) in enumerate(vector_results, start=1):
        cand = candidates.get(doc_id)
        if cand is None:
            cand = FusedCandidate(doc_id=doc_id, final_score=0.0)
            candidates[doc_id] = cand
        cand.vector_score = score
        cand.vector_rank = rank
        cand.final_score += (1.0 - alpha) * (score / vec_max)

    ranked = list(candidates.values())
    ranked.sort(key=lambda c: c.final_score, reverse=True)
    return ranked


class OptionalCrossEncoderReranker:
    """Lazy-loading Cross-Encoder reranker (falls back gracefully when unavailable)."""

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L6-v2") -> None:
        self.model_name = model_name
        self._model = None
        self._attempted = False

    def _ensure_loaded(self) -> bool:
        if self._attempted:
            return self._model is not None
        self._attempted = True
        try:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self.model_name)
        except Exception:
            self._model = None
        return self._model is not None

    @property
    def available(self) -> bool:
        return self._ensure_loaded()

    def rerank(
        self,
        query: str,
        candidates: List[FusedCandidate],
        doc_texts: Dict[int, str],
        top_n: int = 25,
    ) -> List[FusedCandidate]:
        """Rerank top ``top_n`` fused candidates with the cross-encoder if available."""
        if not candidates or not self._ensure_loaded() or self._model is None:
            return candidates

        head = candidates[:top_n]
        tail = candidates[top_n:]
        pairs = [(query, doc_texts.get(c.doc_id, "")) for c in head]
        scores = self._model.predict(pairs)
        for cand, raw_score in zip(head, scores):
            val = float(raw_score)
            cand.rerank_score = val
            cand.final_score = val
        head.sort(key=lambda c: c.final_score, reverse=True)
        return head + tail
