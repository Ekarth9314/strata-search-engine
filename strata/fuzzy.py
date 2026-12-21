"""Fuzzy spelling correction via character trigram index + Damerau-Levenshtein."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Dict, List, Set, Tuple


def _trigrams(word: str) -> Set[str]:
    padded = f"${word}$"
    if len(padded) < 3:
        return {padded}
    return {padded[i : i + 3] for i in range(len(padded) - 2)}


def damerau_levenshtein(a: str, b: str, max_dist: int = 2) -> int:
    """Optimal string alignment (Damerau-Levenshtein) distance with early exit."""
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if abs(la - lb) > max_dist:
        return max_dist + 1

    prev_prev: List[int] = []
    prev = list(range(lb + 1))

    for i in range(1, la + 1):
        curr = [i] + [0] * lb
        row_min = curr[0]
        ca = a[i - 1]
        for j in range(1, lb + 1):
            cb = b[j - 1]
            cost = 0 if ca == cb else 1
            val = min(
                prev[j] + 1,          # deletion
                curr[j - 1] + 1,      # insertion
                prev[j - 1] + cost,   # substitution
            )
            if i > 1 and j > 1 and ca == b[j - 2] and a[i - 2] == cb:
                val = min(val, prev_prev[j - 2] + 1)  # transposition
            curr[j] = val
            if val < row_min:
                row_min = val
        if row_min > max_dist:
            return max_dist + 1
        prev_prev = prev
        prev = curr

    return prev[lb]


class FuzzyMatcher:
    """Character trigram index for fast typo-tolerant query correction."""

    def __init__(self) -> None:
        self._term_freq: Counter[str] = Counter()
        self._trigram_index: Dict[str, Set[str]] = defaultdict(set)

    @property
    def trigram_count(self) -> int:
        return len(self._trigram_index)

    @property
    def vocab_size(self) -> int:
        return len(self._term_freq)

    def add_term(self, term: str, freq: int = 1) -> None:
        if not term or len(term) < 3 or not term.isalpha():
            return
        is_new = term not in self._term_freq
        self._term_freq[term] += freq
        if is_new:
            for tg in _trigrams(term):
                self._trigram_index[tg].add(term)

    def remove_term(self, term: str, freq: int = 1) -> None:
        if term not in self._term_freq:
            return
        self._term_freq[term] -= freq
        if self._term_freq[term] <= 0:
            del self._term_freq[term]
            for tg in _trigrams(term):
                bucket = self._trigram_index.get(tg)
                if bucket:
                    bucket.discard(term)
                    if not bucket:
                        del self._trigram_index[tg]

    def has_term(self, term: str) -> bool:
        return term in self._term_freq

    def correct_term(self, term: str, max_dist: int = 2) -> Tuple[str, int]:
        """Return ``(best_correction, edit_distance)`` for a single query token."""
        lower = term.lower()
        if len(lower) < 3 or not lower.isalpha():
            return lower, 0
        if lower in self._term_freq:
            return lower, 0

        effective_max = 1 if len(lower) <= 4 else max_dist
        tgs = _trigrams(lower)
        candidates: Counter[str] = Counter()
        for tg in tgs:
            for cand in self._trigram_index.get(tg, ()):
                candidates[cand] += 1

        if not candidates:
            return lower, 0

        # Score top trigram-overlapping candidates with exact edit distance
        best_term = lower
        best_key: Tuple[int, int] = (effective_max + 1, 0)
        for cand, _overlap in candidates.most_common(60):
            dist = damerau_levenshtein(lower, cand, max_dist=effective_max)
            if dist <= effective_max:
                freq = self._term_freq[cand]
                cand_key = (dist, -freq)
                if cand_key < best_key:
                    best_key = cand_key
                    best_term = cand

        return (best_term, best_key[0]) if best_term != lower else (lower, 0)

    def correct_query(self, raw_query: str, strict: bool = False) -> str | None:
        """Suggest a corrected query string if any word looks misspelled.

        ``strict`` only accepts one-edit fixes on words of 5+ letters. It is used
        for suggestions and automatic re-search, so that real words such as
        "cake" are not turned into "make".
        """
        words = raw_query.split()
        changed = False
        corrected: List[str] = []
        for word in words:
            # Skip operators, quoted phrases, and field filters
            if ":" in word or word.startswith(('"', "-")):
                corrected.append(word)
                continue
            stripped = word.strip(".,?!;:")
            if not stripped:
                corrected.append(word)
                continue
            best, dist = self.correct_term(stripped)
            if strict and (dist != 1 or len(stripped) < 5):
                dist = 0
            if dist > 0 and best != stripped.lower():
                corrected.append(best)
                changed = True
            else:
                corrected.append(word)
        return " ".join(corrected) if changed else None

    def to_dict(self) -> Dict[str, int]:
        return dict(self._term_freq)

    @classmethod
    def from_dict(cls, data: Dict[str, int]) -> "FuzzyMatcher":
        matcher = cls()
        for term, freq in data.items():
            matcher.add_term(term, freq=int(freq))
        return matcher
