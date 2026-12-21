"""Prefix Trie for fast autocomplete suggestions."""

from __future__ import annotations

import heapq
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

from strata.models import SuggestionItem


@dataclass(slots=True)
class _TrieNode:
    children: Dict[str, "_TrieNode"] = field(default_factory=dict)
    is_end: bool = False
    # Map canonical lowercase text -> (display_text, kind, weight)
    payload: Tuple[str, str, float] | None = None


class PrefixTrie:
    """Case-insensitive prefix trie supporting weighted top-K completion."""

    def __init__(self) -> None:
        self._root = _TrieNode()
        self._count = 0

    def __len__(self) -> int:
        return self._count

    def insert(self, text: str, kind: str = "term", weight: float = 1.0) -> None:
        """Insert a phrase or term into the trie (accumulating weight on duplicates)."""
        cleaned = " ".join(text.strip().split())
        if not cleaned or len(cleaned) < 2:
            return
        key = cleaned.lower()
        node = self._root
        for ch in key:
            nxt = node.children.get(ch)
            if nxt is None:
                nxt = _TrieNode()
                node.children[ch] = nxt
            node = nxt
        if node.is_end and node.payload is not None:
            old_text, old_kind, old_weight = node.payload
            # Prefer higher-value kinds (title > phrase > tag > term)
            priority = {"title": 4, "phrase": 3, "tag": 2, "term": 1}
            chosen_kind = kind if priority.get(kind, 0) > priority.get(old_kind, 0) else old_kind
            chosen_text = cleaned if chosen_kind == kind else old_text
            node.payload = (chosen_text, chosen_kind, old_weight + weight)
        else:
            node.is_end = True
            node.payload = (cleaned, kind, weight)
            self._count += 1

    def suggest(self, prefix: str, limit: int = 8) -> List[SuggestionItem]:
        """Return top-K suggestions matching ``prefix`` sorted by descending weight."""
        key = " ".join(prefix.strip().lower().split())
        if not key:
            return []

        node = self._root
        for ch in key:
            node = node.children.get(ch)
            if node is None:
                return []

        # Bounded DFS collecting up to max_scan nodes so even huge tries stay fast
        heap: List[Tuple[float, str, str]] = []
        stack: List[_TrieNode] = [node]
        scanned = 0
        max_scan = 4000

        while stack and scanned < max_scan:
            curr = stack.pop()
            scanned += 1
            if curr.is_end and curr.payload is not None:
                display, kind, weight = curr.payload
                item = (weight, display, kind)
                if len(heap) < limit:
                    heapq.heappush(heap, item)
                elif weight > heap[0][0]:
                    heapq.heapreplace(heap, item)
            for child in curr.children.values():
                stack.append(child)

        heap.sort(key=lambda x: (-x[0], len(x[1]), x[1].lower()))
        return [
            SuggestionItem(text=display, kind=kind, score=round(weight, 3))  # type: ignore[arg-type]
            for weight, display, kind in heap
        ]

    def to_dict(self) -> List[Tuple[str, str, float]]:
        """Serialize trie entries as a flat list for persistence."""
        entries: List[Tuple[str, str, float]] = []
        stack = [self._root]
        while stack:
            node = stack.pop()
            if node.is_end and node.payload is not None:
                entries.append(node.payload)
            stack.extend(node.children.values())
        return entries

    @classmethod
    def from_dict(cls, entries: List[Tuple[str, str, float]]) -> "PrefixTrie":
        trie = cls()
        for text, kind, weight in entries:
            trie.insert(text, kind=kind, weight=float(weight))
        return trie
