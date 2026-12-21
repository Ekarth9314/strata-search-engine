"""Block-Max WAND (BMW) dynamic pruning over Delta+VByte binary postings.

Implements the Ding & Suel (2011) Block-Max WAND algorithm — the same dynamic
top-K pruning family used in Apache Lucene and Tantivy:
- Maintains a cursor per query term over its compressed posting blocks.
- Uses **term-level** max BM25F upper bounds to locate the pivot term where
  cumulative upper bounds first exceed the current K-th heap threshold.
- Before decoding/scoring a pivot document, checks the **block-level** max
  BM25F upper bound for every contributing term whose current block covers
  that pivot doc. If the refined block-max sum cannot beat the threshold,
  it skips forward to the next block boundary without decoding non-competitive
  postings!
- Upper bounds are mathematically admissible, guaranteeing **exact equivalence**
  to exhaustive top-K BM25F ranking.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

from strata.binary_postings import BinaryPostingsSegment, BlockMeta, DecodeStats

_NO_MORE_DOCS = 1 << 30


def _bm25_contrib(idf: float, wtf: float, k1: float) -> float:
    return idf * (wtf * (k1 + 1.0)) / (wtf + k1) if wtf > 0.0 else 0.0


@dataclass
class WandStats:
    """Per-query dynamic pruning telemetry for Block-Max WAND."""

    used_wand: bool = False
    docs_evaluated: int = 0
    docs_skipped: int = 0
    blocks_total: int = 0
    blocks_decoded: int = 0
    blocks_skipped: int = 0
    bytes_decoded: int = 0
    prune_ratio_pct: float = 0.0

    def to_dict(self) -> Dict[str, int | float | bool]:
        return {
            "used_wand": self.used_wand,
            "docs_evaluated": self.docs_evaluated,
            "docs_skipped": self.docs_skipped,
            "blocks_total": self.blocks_total,
            "blocks_decoded": self.blocks_decoded,
            "blocks_skipped": self.blocks_skipped,
            "bytes_decoded": self.bytes_decoded,
            "prune_ratio_pct": round(self.prune_ratio_pct, 1),
        }


class _TermCursor:
    """Lazy block-decoding cursor over one term's binary posting list."""

    def __init__(
        self,
        segment: BinaryPostingsSegment,
        blocks: List[BlockMeta],
        idf: float,
        k1: float,
        term_max_score: float,
        decode_stats: DecodeStats,
    ) -> None:
        self._seg = segment
        self._blocks = blocks
        self._idf = idf
        self._k1 = k1
        self.term_max_score = term_max_score
        self._stats = decode_stats

        self.block_idx = 0
        self.pos_idx = 0
        self._decoded_block_idx = -1
        self._doc_ids: List[int] = []
        self._wtf_vals: List[float] = []
        self.doc_id: int = 0
        self._exhausted = False
        self.blocks_skipped = 0

        if not blocks:
            self._exhausted = True
            self.doc_id = _NO_MORE_DOCS
        else:
            # Lazily materialize only the first block's head when needed
            self._ensure_decoded()
            self._sync_doc()

    def _ensure_decoded(self) -> None:
        if self.block_idx >= len(self._blocks):
            self._exhausted = True
            self.doc_id = _NO_MORE_DOCS
            return
        if self._decoded_block_idx != self.block_idx:
            self._doc_ids, self._wtf_vals = self._seg.decode_block(
                self._blocks[self.block_idx],
                stats=self._stats,
            )
            self._decoded_block_idx = self.block_idx
            self.pos_idx = 0

    def _sync_doc(self) -> None:
        if self._exhausted or self.pos_idx >= len(self._doc_ids):
            self.doc_id = _NO_MORE_DOCS
            self._exhausted = True
        else:
            self.doc_id = self._doc_ids[self.pos_idx]

    @property
    def current_block_max_doc(self) -> int:
        if self.block_idx >= len(self._blocks):
            return _NO_MORE_DOCS
        return self._blocks[self.block_idx].max_doc_id

    @property
    def current_block_max_score(self) -> float:
        if self.block_idx >= len(self._blocks):
            return 0.0
        return _bm25_contrib(self._idf, self._blocks[self.block_idx].max_wtf, self._k1)

    def block_max_score_at(self, target_doc: int) -> Tuple[float, int]:
        """Return ``(block_max_score, block_max_doc)`` for the block covering ``target_doc``."""
        idx = self.block_idx
        while idx < len(self._blocks) and self._blocks[idx].max_doc_id < target_doc:
            idx += 1
        if idx >= len(self._blocks):
            return 0.0, _NO_MORE_DOCS
        b = self._blocks[idx]
        return _bm25_contrib(self._idf, b.max_wtf, self._k1), b.max_doc_id

    def score_current(self) -> float:
        if self._exhausted:
            return 0.0
        self._ensure_decoded()
        return _bm25_contrib(self._idf, self._wtf_vals[self.pos_idx], self._k1)

    def advance(self, target_doc: int) -> int:
        """Advance cursor to first ``doc_id >= target_doc``, skipping whole blocks."""
        if self._exhausted:
            return _NO_MORE_DOCS
        if self.doc_id >= target_doc:
            return self.doc_id

        # Skip entire compressed blocks using directory skip pointers (max_doc_id)
        if self.block_idx < len(self._blocks) and self._blocks[self.block_idx].max_doc_id < target_doc:
            start_idx = self.block_idx
            while (
                self.block_idx < len(self._blocks)
                and self._blocks[self.block_idx].max_doc_id < target_doc
            ):
                self.block_idx += 1
            # Every block jumped past except the previously decoded one was truly skipped
            self.blocks_skipped += max(0, self.block_idx - start_idx - 1)
            if self.block_idx >= len(self._blocks):
                self._exhausted = True
                self.doc_id = _NO_MORE_DOCS
                return self.doc_id
            self._ensure_decoded()

        # Linear/binary scan inside current decoded block
        lo, hi = self.pos_idx, len(self._doc_ids)
        while lo < hi:
            mid = (lo + hi) // 2
            if self._doc_ids[mid] < target_doc:
                lo = mid + 1
            else:
                hi = mid
        self.pos_idx = lo
        if self.pos_idx >= len(self._doc_ids):
            self.block_idx += 1
            if self.block_idx >= len(self._blocks):
                self._exhausted = True
                self.doc_id = _NO_MORE_DOCS
            else:
                self._ensure_decoded()
                self._sync_doc()
        else:
            self._sync_doc()
        return self.doc_id


def block_max_wand_search(
    segment: BinaryPostingsSegment,
    term_idfs: Dict[str, float],
    k1: float,
    top_k: int,
    allowed_doc_ids: Optional[Set[int]] = None,
    excluded_doc_ids: Optional[Set[int]] = None,
    active_check=None,
) -> Tuple[List[Tuple[int, float]], WandStats]:
    """Run exact Block-Max WAND top-K BM25F scoring over a binary VByte segment."""
    if top_k <= 0 or not term_idfs:
        return [], WandStats(used_wand=True)

    decode_stats = DecodeStats()
    cursors: List[_TermCursor] = []
    blocks_total = 0
    total_postings = 0

    for term, idf in term_idfs.items():
        if idf <= 0.0:
            continue
        blocks = segment.get_blocks(term)
        if not blocks:
            continue
        blocks_total += len(blocks)
        total_postings += sum(b.doc_count for b in blocks)
        t_max_wtf = segment.get_term_max_wtf(term)
        t_max_score = _bm25_contrib(idf, t_max_wtf, k1)
        cur = _TermCursor(segment, blocks, idf, k1, t_max_score, decode_stats)
        if cur.doc_id != _NO_MORE_DOCS:
            cursors.append(cur)

    if not cursors:
        return [], WandStats(used_wand=True, blocks_total=blocks_total)

    # Min-heap of top-K (score, doc_id)
    top_heap: List[Tuple[float, int]] = []
    threshold = 0.0
    docs_evaluated = 0
    eps = 1e-12

    while True:
        # Remove exhausted cursors and sort by current doc_id
        cursors = [c for c in cursors if c.doc_id != _NO_MORE_DOCS]
        if not cursors:
            break
        cursors.sort(key=lambda c: c.doc_id)

        # Find pivot term where sum of term upper bounds > threshold
        upper = 0.0
        pivot_idx = -1
        for i, cur in enumerate(cursors):
            upper += cur.term_max_score
            if upper > threshold + eps:
                pivot_idx = i
                break
        if pivot_idx == -1:
            break

        pivot_doc = cursors[pivot_idx].doc_id

        # Case 1: Leading cursor is already at pivot_doc -> check Block-Max upper bound!
        if cursors[0].doc_id == pivot_doc:
            # Compute tight block-level upper bound across all cursors aligned <= pivot_doc
            bm_upper = 0.0
            min_block_max_doc = _NO_MORE_DOCS
            for cur in cursors:
                if cur.doc_id > pivot_doc:
                    break
                b_score, b_max_doc = cur.block_max_score_at(pivot_doc)
                bm_upper += b_score
                if b_max_doc < min_block_max_doc:
                    min_block_max_doc = b_max_doc

            if bm_upper > threshold + eps:
                # Score pivot_doc across all cursors positioned at it
                allowed = (
                    (allowed_doc_ids is None or pivot_doc in allowed_doc_ids)
                    and (excluded_doc_ids is None or pivot_doc not in excluded_doc_ids)
                    and (active_check is None or active_check(pivot_doc))
                )
                if allowed:
                    score = 0.0
                    for cur in cursors:
                        if cur.doc_id == pivot_doc:
                            score += cur.score_current()
                            cur.advance(pivot_doc + 1)
                        elif cur.doc_id < pivot_doc:
                            cur.advance(pivot_doc + 1)
                        else:
                            break
                    docs_evaluated += 1
                    if score > 0.0:
                        if len(top_heap) < top_k:
                            heapq.heappush(top_heap, (score, pivot_doc))
                            if len(top_heap) == top_k:
                                threshold = top_heap[0][0]
                        elif score > threshold:
                            heapq.heapreplace(top_heap, (score, pivot_doc))
                            threshold = top_heap[0][0]
                else:
                    for cur in cursors:
                        if cur.doc_id <= pivot_doc:
                            cur.advance(pivot_doc + 1)
                        else:
                            break
            else:
                # BLOCK-MAX PRUNING: skip forward past the tightest block end!
                jump_to = max(pivot_doc + 1, min_block_max_doc + 1)
                # Advance the cursor with the largest upper bound among <= pivot_doc
                best_cur = max(
                    (c for c in cursors if c.doc_id <= pivot_doc),
                    key=lambda c: c.term_max_score,
                )
                # Cap jump at first cursor strictly beyond pivot_doc so no later term is missed
                next_greater = _NO_MORE_DOCS
                for c in cursors:
                    if c.doc_id > pivot_doc:
                        next_greater = c.doc_id
                        break
                target = min(jump_to, next_greater)
                if target <= pivot_doc:
                    target = pivot_doc + 1
                best_cur.advance(target)
        else:
            # Case 2: Advance the highest-upper-bound cursor strictly BEFORE pivot_doc
            preceding = [c for c in cursors[:pivot_idx] if c.doc_id < pivot_doc]
            best_cur = max(preceding, key=lambda c: c.term_max_score)
            best_cur.advance(pivot_doc)

    results = sorted([(doc_id, score) for score, doc_id in top_heap], key=lambda x: -x[1])
    blocks_skipped = max(0, blocks_total - decode_stats.blocks_decoded)
    docs_skipped = max(0, total_postings - docs_evaluated)
    prune_pct = (blocks_skipped / blocks_total * 100.0) if blocks_total > 0 else 0.0

    stats = WandStats(
        used_wand=True,
        docs_evaluated=docs_evaluated,
        docs_skipped=docs_skipped,
        blocks_total=blocks_total,
        blocks_decoded=decode_stats.blocks_decoded,
        blocks_skipped=blocks_skipped,
        bytes_decoded=decode_stats.bytes_decoded,
        prune_ratio_pct=prune_pct,
    )
    return results, stats
