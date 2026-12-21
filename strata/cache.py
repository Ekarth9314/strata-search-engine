"""Thread-safe LRU Query Cache with TTL and index-version invalidation."""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from typing import Any, Dict, Generic, Optional, TypeVar

T = TypeVar("T")


class LRUQueryCache(Generic[T]):
    """O(1) LRU cache with automatic TTL expiry & instant write invalidation."""

    def __init__(self, max_size: int = 512, ttl_seconds: float = 300.0) -> None:
        self.max_size = max(16, max_size)
        self.ttl_seconds = ttl_seconds
        self._store: "OrderedDict[str, tuple[float, int, T]]" = OrderedDict()
        self._lock = threading.Lock()
        self._version = 0

        self.hits = 0
        self.misses = 0
        self.evictions = 0

    def bump_version(self) -> None:
        """Invalidate all cached entries in O(1) after an index mutation."""
        with self._lock:
            self._version += 1
            self._store.clear()

    def get(self, key: str) -> Optional[T]:
        now = time.monotonic()
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                self.misses += 1
                return None
            expires_at, ver, value = entry
            if ver != self._version or now > expires_at:
                del self._store[key]
                self.misses += 1
                return None
            self._store.move_to_end(key)
            self.hits += 1
            return value

    def set(self, key: str, value: T) -> None:
        expires_at = time.monotonic() + self.ttl_seconds
        with self._lock:
            if key in self._store:
                self._store.move_to_end(key)
            self._store[key] = (expires_at, self._version, value)
            while len(self._store) > self.max_size:
                self._store.popitem(last=False)
                self.evictions += 1

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return (self.hits / total) if total > 0 else 0.0

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "size": len(self._store),
                "max_size": self.max_size,
                "version": self._version,
                "hits": self.hits,
                "misses": self.misses,
                "evictions": self.evictions,
                "hit_rate": round(self.hit_rate, 4),
            }
