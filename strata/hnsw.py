"""Hierarchical Navigable Small World (HNSW) graph ANN index built from scratch.

Implements the core multi-layer proximity graph described by Malkov & Yashunin
(2016) over L2-normalized float32 vectors:
- Exponential level generation: ``level = floor(-ln(U) * mL)``
- Greedy search through upper layers down to layer 1
- Beam search (``ef_search`` / ``ef_construction``) at target layers using
  min/max heaps
- Bidirectional edge linking with degree cap pruning (``M`` and ``M_max0 = 2M``)
- Soft-delete masking so tombstoned docs are skipped during result emission
"""

from __future__ import annotations

import heapq
import math
from typing import Dict, List, Optional, Set, Tuple

import numpy as np


class HNSWIndex:
    """In-memory HNSW approximate nearest neighbor index over cosine distance."""

    def __init__(
        self,
        m: int = 16,
        ef_construction: int = 100,
        ef_search: int = 64,
        seed: int = 42,
    ) -> None:
        self.m = max(4, m)
        self.m_max0 = self.m * 2
        self.ef_construction = max(self.m, ef_construction)
        self.ef_search = max(10, ef_search)
        self._ml = 1.0 / math.log(self.m)
        self._rng = np.random.default_rng(seed)

        # Stored unit vectors aligned with node IDs (0..N-1)
        self._vectors: List[np.ndarray] = []
        self._node_to_doc: List[int] = []
        self._doc_to_node: Dict[int, int] = {}
        self._active: List[bool] = []
        self._levels: List[int] = []

        # layers[level][node_id] -> list of neighbor node_ids
        self._layers: List[Dict[int, List[int]]] = []
        self._entry_point: Optional[int] = None
        self._max_level: int = -1

    @property
    def size(self) -> int:
        return sum(self._active)

    @property
    def num_layers(self) -> int:
        return len(self._layers)

    def _sample_level(self) -> int:
        u = float(self._rng.uniform(1e-9, 1.0))
        return int(-math.log(u) * self._ml)

    def _dist(self, a: np.ndarray, b: np.ndarray) -> float:
        # Cosine distance for unit-normalized vectors: 1 - dot(a, b)
        return float(1.0 - np.dot(a, b))

    def _search_layer_greedy(self, query: np.ndarray, entry: int, level: int) -> int:
        curr = entry
        curr_dist = self._dist(query, self._vectors[curr])
        graph = self._layers[level]
        while True:
            improved = False
            for nbr in graph.get(curr, ()):
                d = self._dist(query, self._vectors[nbr])
                if d < curr_dist:
                    curr = nbr
                    curr_dist = d
                    improved = True
            if not improved:
                break
        return curr

    def _search_layer(
        self,
        query: np.ndarray,
        entry: int,
        ef: int,
        level: int,
    ) -> List[Tuple[float, int]]:
        """Beam search returning up to ``ef`` closest ``(distance, node_id)`` pairs."""
        visited: Set[int] = {entry}
        entry_dist = self._dist(query, self._vectors[entry])
        # Min-heap of candidates to expand: (dist, node_id)
        candidates: List[Tuple[float, int]] = [(entry_dist, entry)]
        # Max-heap of best results kept: (-dist, node_id)
        results: List[Tuple[float, int]] = [(-entry_dist, entry)]
        graph = self._layers[level]

        while candidates:
            c_dist, c_node = heapq.heappop(candidates)
            worst_dist = -results[0][0]
            if c_dist > worst_dist and len(results) >= ef:
                break

            for nbr in graph.get(c_node, ()):
                if nbr in visited:
                    continue
                visited.add(nbr)
                d = self._dist(query, self._vectors[nbr])
                if len(results) < ef or d < -results[0][0]:
                    heapq.heappush(candidates, (d, nbr))
                    heapq.heappush(results, (-d, nbr))
                    if len(results) > ef:
                        heapq.heappop(results)

        out = [(-neg_d, nid) for neg_d, nid in results]
        out.sort(key=lambda pair: pair[0])
        return out

    def _select_neighbors_heuristic(
        self,
        base_vec: np.ndarray,
        candidates: List[Tuple[float, int]],
        max_conn: int,
    ) -> List[int]:
        """Diversity-aware neighbor pruning (Algorithm 4 heuristic from HNSW paper)."""
        selected: List[int] = []
        for dist_to_base, cid in candidates:
            if len(selected) >= max_conn:
                break
            c_vec = self._vectors[cid]
            good = True
            for sid in selected:
                if self._dist(c_vec, self._vectors[sid]) < dist_to_base:
                    good = False
                    break
            if good:
                selected.append(cid)

        # Backfill if heuristic was overly strict
        if len(selected) < max_conn:
            seen = set(selected)
            for _, cid in candidates:
                if cid not in seen:
                    selected.append(cid)
                    seen.add(cid)
                    if len(selected) >= max_conn:
                        break
        return selected

    def add(self, doc_id: int, vector: np.ndarray) -> None:
        """Insert a single L2-normalized vector into the HNSW graph."""
        vec = np.asarray(vector, dtype=np.float32)
        node_id = len(self._vectors)
        level = self._sample_level()

        self._vectors.append(vec)
        self._node_to_doc.append(doc_id)
        self._doc_to_node[doc_id] = node_id
        self._active.append(True)
        self._levels.append(level)

        while len(self._layers) <= level:
            self._layers.append({})

        for lv in range(level + 1):
            self._layers[lv][node_id] = []

        if self._entry_point is None:
            self._entry_point = node_id
            self._max_level = level
            return

        curr = self._entry_point
        # 1. Greedy descent from top layer down to level + 1
        for lv in range(self._max_level, level, -1):
            curr = self._search_layer_greedy(vec, curr, lv)

        # 2. Beam search & bidirectional wiring on layers min(level, max_level)..0
        for lv in range(min(level, self._max_level), -1, -1):
            nearest = self._search_layer(vec, curr, self.ef_construction, lv)
            max_conn = self.m_max0 if lv == 0 else self.m
            neighbors = self._select_neighbors_heuristic(vec, nearest, max_conn)
            self._layers[lv][node_id] = neighbors

            # Wire reverse edges and prune if over degree cap
            for nbr in neighbors:
                nbr_list = self._layers[lv].setdefault(nbr, [])
                if node_id not in nbr_list:
                    nbr_list.append(node_id)
                if len(nbr_list) > max_conn:
                    nbr_vec = self._vectors[nbr]
                    scored = sorted(
                        ((self._dist(nbr_vec, self._vectors[x]), x) for x in nbr_list),
                        key=lambda p: p[0],
                    )
                    self._layers[lv][nbr] = self._select_neighbors_heuristic(
                        nbr_vec, scored, max_conn
                    )

            if nearest:
                curr = nearest[0][1]

        if level > self._max_level:
            self._entry_point = node_id
            self._max_level = level

    def build(self, doc_ids: List[int], matrix: np.ndarray) -> None:
        """Bulk-build the HNSW graph over an aligned matrix of unit vectors."""
        self.__init__(
            m=self.m,
            ef_construction=self.ef_construction,
            ef_search=self.ef_search,
        )
        for doc_id, vec in zip(doc_ids, matrix):
            self.add(doc_id, vec)

    def remove(self, doc_id: int) -> None:
        """Soft-delete a document node from search emission."""
        node_id = self._doc_to_node.pop(doc_id, None)
        if node_id is not None and node_id < len(self._active):
            self._active[node_id] = False

    def search(
        self,
        query: np.ndarray,
        top_k: int = 50,
        ef: Optional[int] = None,
        allowed_doc_ids: Optional[Set[int]] = None,
    ) -> List[Tuple[int, float]]:
        """Return top-K ``(doc_id, cosine_similarity)`` pairs using HNSW."""
        if self._entry_point is None or not self._vectors:
            return []

        q = np.asarray(query, dtype=np.float32)
        curr = self._entry_point
        for lv in range(self._max_level, 0, -1):
            curr = self._search_layer_greedy(q, curr, lv)

        eff_ef = max(ef or self.ef_search, top_k * 2 if allowed_doc_ids else top_k)
        # Expand beam further when heavy facet filtering is active
        if allowed_doc_ids is not None:
            eff_ef = min(len(self._vectors), max(eff_ef, top_k * 4))

        found = self._search_layer(q, curr, eff_ef, level=0)
        results: List[Tuple[int, float]] = []
        for dist, nid in found:
            if not self._active[nid]:
                continue
            did = self._node_to_doc[nid]
            if allowed_doc_ids is not None and did not in allowed_doc_ids:
                continue
            sim = 1.0 - dist
            if sim > 0.0:
                results.append((did, sim))
                if len(results) >= top_k:
                    break
        return results
