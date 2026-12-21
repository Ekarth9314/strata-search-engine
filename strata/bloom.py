"""Space-efficient Bloom filter for O(k) negative term-lookup pruning.

Uses Kirsch-Mitzenmacher double hashing over ``blake2b`` digests:
``h_i(x) = (h1(x) + i * h2(x)) mod m``.
Guarantees zero false negatives with tunable false-positive probability ``p``.
"""

from __future__ import annotations

import hashlib
import math
from typing import Iterable


class BloomFilter:
    """Compact bit-array Bloom filter supporting O(k) membership tests."""

    def __init__(self, expected_items: int = 10_000, false_positive_rate: float = 0.01) -> None:
        n = max(64, expected_items)
        p = min(max(false_positive_rate, 1e-6), 0.25)

        # Optimal bit-array size m and hash function count k
        m = int(-n * math.log(p) / (math.log(2) ** 2))
        k = max(1, round((m / n) * math.log(2)))

        self.expected_items = n
        self.false_positive_rate = p
        self.num_bits = max(64, m)
        self.num_hashes = k
        self._bits = bytearray((self.num_bits + 7) // 8)
        self._items_added = 0
        self.negative_hits = 0
        self.total_checks = 0

    def _hashes(self, item: str) -> tuple[int, int]:
        digest = hashlib.blake2b(item.encode("utf-8"), digest_size=16).digest()
        h1 = int.from_bytes(digest[:8], "little")
        h2 = int.from_bytes(digest[8:], "little") | 1  # Ensure odd stride
        return h1, h2

    def add(self, item: str) -> None:
        h1, h2 = self._hashes(item)
        m = self.num_bits
        bits = self._bits
        for i in range(self.num_hashes):
            idx = (h1 + i * h2) % m
            bits[idx >> 3] |= 1 << (idx & 7)
        self._items_added += 1

    def add_all(self, items: Iterable[str]) -> None:
        for item in items:
            self.add(item)

    def __contains__(self, item: str) -> bool:
        self.total_checks += 1
        h1, h2 = self._hashes(item)
        m = self.num_bits
        bits = self._bits
        for i in range(self.num_hashes):
            idx = (h1 + i * h2) % m
            if not (bits[idx >> 3] & (1 << (idx & 7))):
                self.negative_hits += 1
                return False
        return True

    @property
    def size_bytes(self) -> int:
        return len(self._bits)

    @property
    def estimated_fpr(self) -> float:
        if self._items_added == 0:
            return 0.0
        exponent = -self.num_hashes * self._items_added / self.num_bits
        return (1.0 - math.exp(exponent)) ** self.num_hashes

    def stats(self) -> dict[str, object]:
        return {
            "num_bits": self.num_bits,
            "num_hashes": self.num_hashes,
            "size_bytes": self.size_bytes,
            "items_added": self._items_added,
            "estimated_fpr": round(self.estimated_fpr, 5),
            "checks": self.total_checks,
            "negative_skips": self.negative_hits,
        }
