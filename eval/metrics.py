"""Information retrieval evaluation metrics implemented from scratch."""

from __future__ import annotations

import math
from typing import Dict, List, Set


def dcg_at_k(relevances: List[int], k: int = 10) -> float:
    """Discounted Cumulative Gain at cutoff K."""
    total = 0.0
    for idx, rel in enumerate(relevances[:k], start=1):
        if rel > 0:
            total += (2**rel - 1) / math.log2(idx + 1)
    return total


def ndcg_at_k(ranked_doc_ids: List[str], qrels: Dict[str, int], k: int = 10) -> float:
    """Normalized Discounted Cumulative Gain at K with graded relevance."""
    if not qrels:
        return 0.0
    rels = [qrels.get(doc_id, 0) for doc_id in ranked_doc_ids[:k]]
    actual = dcg_at_k(rels, k)
    ideal_rels = sorted(qrels.values(), reverse=True)
    ideal = dcg_at_k(ideal_rels, k)
    return (actual / ideal) if ideal > 0 else 0.0


def mrr_at_k(ranked_doc_ids: List[str], relevant_ids: Set[str], k: int = 10) -> float:
    """Reciprocal Rank of the first relevant result within top K."""
    if not relevant_ids:
        return 0.0
    for idx, doc_id in enumerate(ranked_doc_ids[:k], start=1):
        if doc_id in relevant_ids:
            return 1.0 / idx
    return 0.0


def recall_at_k(ranked_doc_ids: List[str], relevant_ids: Set[str], k: int = 10) -> float:
    """Fraction of all relevant documents recovered in top K."""
    if not relevant_ids:
        return 0.0
    found = sum(1 for doc_id in ranked_doc_ids[:k] if doc_id in relevant_ids)
    return found / len(relevant_ids)


def precision_at_k(ranked_doc_ids: List[str], relevant_ids: Set[str], k: int = 5) -> float:
    """Fraction of top-K returned documents that are relevant."""
    if k <= 0:
        return 0.0
    found = sum(1 for doc_id in ranked_doc_ids[:k] if doc_id in relevant_ids)
    return found / k
