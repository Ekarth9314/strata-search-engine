"""BM25F (field-weighted Okapi BM25) ranker implemented from scratch.

Supports:
- Per-field weights (title > tags > body) and per-field length normalization ``b``.
- Field-specific query constraints (e.g. ``title:transformer``).
- Exact phrase matching via positional postings + phrase proximity bonus.
- Negative/excluded terms (``-survey``).
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Dict, List, Optional, Set, Tuple

from strata.binary_postings import BinaryPostingsSegment
from strata.inverted_index import FIELDS, InvertedIndex
from strata.models import ParsedQuery
from strata.wand import WandStats, block_max_wand_search

DEFAULT_FIELD_WEIGHTS: Dict[str, float] = {
    "title": 3.0,
    "tags": 2.0,
    "body": 1.0,
}

DEFAULT_FIELD_B: Dict[str, float] = {
    "title": 0.55,
    "tags": 0.40,
    "body": 0.75,
}


class BM25FRanker:
    """Field-weighted Okapi BM25 ranker over an :class:`InvertedIndex`."""

    def __init__(
        self,
        index: InvertedIndex,
        k1: float = 1.4,
        field_weights: Dict[str, float] | None = None,
        field_b: Dict[str, float] | None = None,
        phrase_boost: float = 1.75,
        binary_segment: Optional[BinaryPostingsSegment] = None,
    ) -> None:
        self.index = index
        self.k1 = k1
        self.field_weights = field_weights or dict(DEFAULT_FIELD_WEIGHTS)
        self.field_b = field_b or dict(DEFAULT_FIELD_B)
        self.phrase_boost = phrase_boost
        self.binary_segment: Optional[BinaryPostingsSegment] = binary_segment
        self.last_wand_stats: WandStats = WandStats()

    def attach_binary_segment(self, segment: Optional[BinaryPostingsSegment]) -> None:
        """Attach a compiled Delta+VByte binary segment for Block-Max WAND execution."""
        self.binary_segment = segment

    def build_binary_segment(self, block_size: int = 64) -> BinaryPostingsSegment:
        """Compile the active index postings into a binary VByte segment."""
        seg = BinaryPostingsSegment.build_from_index(
            self.index,
            field_weights=self.field_weights,
            field_b=self.field_b,
            block_size=block_size,
        )
        self.binary_segment = seg
        return seg

    def _idf(self, term: str) -> float:
        n = self.index.active_doc_count
        df = self.index.doc_freq.get(term, 0)
        if n == 0 or df == 0:
            return 0.0
        # Robertson-Sparck Jones IDF smoothed to stay strictly non-negative
        return math.log(1.0 + (n - df + 0.5) / (df + 0.5))

    def search(
        self,
        parsed: ParsedQuery,
        top_k: int = 50,
        allowed_doc_ids: Optional[Set[int]] = None,
        use_wand: bool = True,
    ) -> Tuple[List[Tuple[int, float]], Dict[int, float]]:
        """Rank matching documents using BM25F (via Block-Max WAND when eligible).

        Returns ``(ranked_pairs, phrase_bonus_map)`` where ``ranked_pairs`` is
        sorted descending as ``[(internal_doc_id, bm25f_score), ...]``.
        """
        self.last_wand_stats = WandStats()
        n = self.index.active_doc_count
        if n == 0:
            return [], {}

        # Fast Block-Max WAND path over compressed Delta+VByte binary postings
        # for standard free-text queries (with optional facet filters & exclusions).
        can_use_wand = (
            use_wand
            and self.binary_segment is not None
            and not parsed.phrases
            and not parsed.field_terms
            and bool(parsed.terms)
        )
        if can_use_wand:
            excluded_docs: Set[int] = set()
            for ex_term in parsed.excluded_terms:
                if not self.index.has_term_fast(ex_term):
                    continue
                for field in FIELDS:
                    posting_map = self.index.postings[field].get(ex_term)
                    if posting_map:
                        excluded_docs.update(posting_map.keys())
            term_idfs: Dict[str, float] = {}
            for term in dict.fromkeys(parsed.terms):
                if not self.index.has_term_fast(term):
                    continue
                idf = self._idf(term)
                if idf > 0.0:
                    term_idfs[term] = idf
            if not term_idfs:
                self.last_wand_stats = WandStats(used_wand=True)
                return [], {}
            assert self.binary_segment is not None
            results, w_stats = block_max_wand_search(
                self.binary_segment,
                term_idfs=term_idfs,
                k1=self.k1,
                top_k=top_k,
                allowed_doc_ids=allowed_doc_ids,
                excluded_doc_ids=excluded_docs or None,
                active_check=self.index.is_active,
            )
            self.last_wand_stats = w_stats
            return results, {}

        # Collect pseudo-tf per doc across weighted fields
        pseudo_tf: Dict[int, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
        avg_lens = {f: max(self.index.avg_doc_length(f), 1.0) for f in FIELDS}

        query_terms: List[str] = list(dict.fromkeys(parsed.terms))
        for phrase in parsed.phrases:
            for tok in phrase:
                if tok not in query_terms:
                    query_terms.append(tok)

        # Accumulate BM25F weighted pseudo-term-frequency across fields
        for term in query_terms:
            # Fast Bloom-filter negative pruning before touching posting maps
            if not self.index.has_term_fast(term):
                continue
            for field in FIELDS:
                posting_map = self.index.postings[field].get(term)
                if not posting_map:
                    continue
                weight = self.field_weights[field]
                b = self.field_b[field]
                avg_dl = avg_lens[field]
                doc_lens = self.index.doc_lengths[field]

                for doc_id, positions in posting_map.items():
                    if not self.index.is_active(doc_id):
                        continue
                    if allowed_doc_ids is not None and doc_id not in allowed_doc_ids:
                        continue
                    tf = len(positions)
                    dl = doc_lens.get(doc_id, 0)
                    norm = 1.0 - b + b * (dl / avg_dl)
                    pseudo_tf[doc_id][term] += weight * (tf / max(norm, 1e-6))

        # Apply explicit field-scoped terms (e.g. title:attention)
        required_docs: Optional[Set[int]] = None
        for field, f_terms in parsed.field_terms.items():
            if field not in FIELDS:
                continue
            field_postings = self.index.postings[field]
            for term in f_terms:
                posting_map = field_postings.get(term)
                if not posting_map:
                    return [], {}
                matched = {
                    doc_id
                    for doc_id in posting_map
                    if self.index.is_active(doc_id)
                    and (allowed_doc_ids is None or doc_id in allowed_doc_ids)
                }
                required_docs = matched if required_docs is None else (required_docs & matched)
                avg_dl = avg_lens[field]
                b = self.field_b[field]
                weight = self.field_weights[field] * 1.5
                doc_lens = self.index.doc_lengths[field]
                for doc_id in matched:
                    tf = len(posting_map[doc_id])
                    dl = doc_lens.get(doc_id, 0)
                    norm = 1.0 - b + b * (dl / avg_dl)
                    pseudo_tf[doc_id][term] += weight * (tf / max(norm, 1e-6))

        # Enforce exact phrase constraints (match in title OR body OR tags)
        phrase_bonus: Dict[int, float] = defaultdict(float)
        for phrase in parsed.phrases:
            phrase_hits: Set[int] = set()
            title_hits = self.index.find_phrase_matches(phrase, "title")
            body_hits = self.index.find_phrase_matches(phrase, "body")
            tag_hits = self.index.find_phrase_matches(phrase, "tags")
            phrase_hits |= title_hits | body_hits | tag_hits
            if allowed_doc_ids is not None:
                phrase_hits &= allowed_doc_ids
            required_docs = phrase_hits if required_docs is None else (required_docs & phrase_hits)
            for doc_id in title_hits:
                phrase_bonus[doc_id] += self.phrase_boost * 1.4
            for doc_id in body_hits - title_hits:
                phrase_bonus[doc_id] += self.phrase_boost

        if required_docs is not None and not required_docs:
            return [], {}

        # Exclude documents containing negated terms (e.g. -survey)
        excluded_docs: Set[int] = set()
        for ex_term in parsed.excluded_terms:
            for field in FIELDS:
                posting_map = self.index.postings[field].get(ex_term)
                if posting_map:
                    excluded_docs.update(posting_map.keys())

        # Compute final BM25F score per candidate document
        all_scored_terms = set(query_terms)
        for f_terms in parsed.field_terms.values():
            all_scored_terms.update(f_terms)
        idfs = {term: self._idf(term) for term in all_scored_terms}

        scores: List[Tuple[int, float]] = []
        candidates = (
            required_docs if required_docs is not None else set(pseudo_tf.keys())
        )
        for doc_id in candidates:
            if doc_id in excluded_docs or not self.index.is_active(doc_id):
                continue
            tf_map = pseudo_tf.get(doc_id)
            if not tf_map:
                continue
            score = 0.0
            for term, w_tf in tf_map.items():
                idf = idfs.get(term, 0.0)
                score += idf * (w_tf * (self.k1 + 1.0)) / (w_tf + self.k1)
            score += phrase_bonus.get(doc_id, 0.0)
            if score > 0.0:
                scores.append((doc_id, score))

        scores.sort(key=lambda item: item[1], reverse=True)
        return scores[:top_k], dict(phrase_bonus)
