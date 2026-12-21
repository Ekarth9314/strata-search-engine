"""Advanced IR ranking algorithms: MMR diversity reranking & PRF query expansion."""

from __future__ import annotations

import math
from collections import Counter
from typing import Dict, List, Set, Tuple

import numpy as np

from strata.fusion import FusedCandidate
from strata.inverted_index import InvertedIndex
from strata.tokenizer import Analyzer


def mmr_rerank(
    candidates: List[FusedCandidate],
    doc_vectors: Dict[int, np.ndarray],
    lambda_mult: float = 0.72,
    top_k: int = 25,
) -> List[FusedCandidate]:
    """Maximal Marginal Relevance (Carbonell & Goldstein, 1998).

    Greedily picks documents balancing query relevance and novelty relative to
    already-selected results:
        ``MMR(d) = lambda * rel(d) - (1 - lambda) * max_{s in S} sim(d, s)``
    """
    if len(candidates) <= 2:
        return candidates

    pool = list(candidates[: max(top_k, 10)])
    tail = candidates[max(top_k, 10) :]

    scores = [c.final_score for c in pool]
    max_s = max(scores) or 1.0
    min_s = min(scores)
    span = (max_s - min_s) if max_s > min_s else 1.0
    norm_rel = {c.doc_id: (c.final_score - min_s) / span for c in pool}

    selected: List[FusedCandidate] = []
    remaining = list(pool)

    # First pick is always the highest-scoring document
    selected.append(remaining.pop(0))

    while remaining and len(selected) < top_k:
        best_idx = 0
        best_mmr = -1e9
        for idx, cand in enumerate(remaining):
            rel = norm_rel[cand.doc_id]
            v_c = doc_vectors.get(cand.doc_id)
            max_sim = 0.0
            if v_c is not None:
                for sel in selected:
                    v_s = doc_vectors.get(sel.doc_id)
                    if v_s is not None:
                        sim = float(np.dot(v_c, v_s))
                        if sim > max_sim:
                            max_sim = sim
            mmr_score = lambda_mult * rel - (1.0 - lambda_mult) * max_sim
            if mmr_score > best_mmr:
                best_mmr = mmr_score
                best_idx = idx
        selected.append(remaining.pop(best_idx))

    return selected + remaining + tail


def pseudo_relevance_expand(
    index: InvertedIndex,
    analyzer: Analyzer,
    original_terms: List[str],
    top_doc_ids: List[int],
    max_expansion_terms: int = 3,
) -> List[str]:
    """RM3-inspired Pseudo-Relevance Feedback (PRF) query expansion.

    Inspects the top-K initial hits and extracts the highest TF*IDF
    co-occurring terms not already present in the user's query.
    """
    if not top_doc_ids:
        return []

    n_docs = max(index.active_doc_count, 1)
    existing_stems: Set[str] = set(original_terms)
    candidate_weights: Counter[str] = Counter()

    for rank, doc_id in enumerate(top_doc_ids[:4], start=1):
        doc = index.get_document_by_internal_id(doc_id)
        if doc is None:
            continue
        rank_weight = 1.0 / rank
        tokens = analyzer.tokenize_with_positions(f"{doc.title} {doc.body}")
        tf = Counter(t.raw for t in tokens if len(t.raw) >= 4 and t.raw.isalpha())
        term_to_stem = {t.raw: t.term for t in tokens}
        for raw, count in tf.items():
            stem = term_to_stem[raw]
            if stem in existing_stems:
                continue
            df = index.doc_freq.get(stem, 0)
            if df <= 0 or df > n_docs * 0.45:
                continue
            idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            candidate_weights[raw] += rank_weight * (1.0 + math.log(count)) * idf

    expanded: List[str] = []
    seen_stems: Set[str] = set(existing_stems)
    for raw, _score in candidate_weights.most_common(12):
        stem_list = analyzer.tokenize(raw)
        stem = stem_list[0] if stem_list else raw
        if stem in seen_stems:
            continue
        seen_stems.add(stem)
        expanded.append(raw)
        if len(expanded) >= max_expansion_terms:
            break
    return expanded
