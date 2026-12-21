"""Custom tech-aware tokenizer, stopword filter, and Porter-style stemmer.

Built from scratch with zero external NLP dependencies. Preserves technical
identifiers such as ``c++``, ``c#``, ``node.js``, ``http/2``, ``gpt-4``, and
hyphenated compounds while also emitting split sub-tokens for high recall.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import List, Set

STOPWORDS: Set[str] = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "but", "by",
    "can", "could", "did", "do", "does", "doing", "done", "each", "for", "from",
    "had", "has", "have", "having", "he", "her", "here", "hers", "him", "his",
    "how", "i", "if", "in", "into", "is", "it", "its", "may", "me", "might",
    "more", "most", "my", "no", "nor", "not", "of", "on", "once", "only", "or",
    "other", "our", "ours", "out", "over", "own", "same", "she", "should", "so",
    "some", "such", "than", "that", "the", "their", "theirs", "them", "then",
    "there", "these", "they", "this", "those", "through", "to", "too", "under",
    "until", "up", "very", "was", "we", "were", "what", "when", "where",
    "which", "while", "who", "whom", "why", "will", "with", "would", "you",
    "your", "yours", "via", "using", "based", "also", "paper", "propose",
    "proposed", "show", "shown", "results", "method", "methods", "approach",
}

# Match technical tokens first (c++, c#, node.js, http/2, f1, gpt-4, etc.)
_TOKEN_RE = re.compile(
    r"""
    [a-z0-9]+(?:[+\#]{1,2})                          # c++, c#, g++
    | [a-z0-9]+(?:[.\-/][a-z0-9]+)+                  # node.js, http/2, bm25-f, bert-base
    | [a-z0-9]+                                      # plain alphanumeric words/numbers
    """,
    re.VERBOSE | re.IGNORECASE,
)

# Consonants helper for simple Porter-style measure calculation
_VOWELS = frozenset("aeiou")


def _has_vowel(stem: str) -> bool:
    return any(ch in _VOWELS for ch in stem)


def _stem_word(word: str) -> str:
    """Lightweight deterministic Porter-style suffix stemmer written from scratch.

    Preserves short words, numbers, and technical identifiers containing symbols.
    """
    if len(word) <= 3:
        return word
    if not word.isalpha():
        return word

    w = word

    # Step 1a: plurals
    if w.endswith("sses"):
        w = w[:-2]
    elif w.endswith("ies") and len(w) > 4:
        w = w[:-2]
    elif not w.endswith("ss") and w.endswith("s"):
        w = w[:-1]

    # Step 1b: past / progressive
    if w.endswith("eed"):
        if len(w) > 5:
            w = w[:-1]
    elif w.endswith("ing") and len(w) > 5 and _has_vowel(w[:-3]):
        stem = w[:-3]
        if len(stem) >= 3 and stem[-1] == stem[-2] and stem[-1] not in "lsz":
            stem = stem[:-1]
        elif stem.endswith(("at", "bl", "iz")):
            stem = stem + "e"
        w = stem
    elif w.endswith("ed") and len(w) > 4 and _has_vowel(w[:-2]):
        stem = w[:-2]
        if len(stem) >= 3 and stem[-1] == stem[-2] and stem[-1] not in "lsz":
            stem = stem[:-1]
        elif stem.endswith(("at", "bl", "iz")):
            stem = stem + "e"
        w = stem

    # Step 1c: trailing y -> i
    if w.endswith("y") and len(w) > 3 and _has_vowel(w[:-1]):
        w = w[:-1] + "i"

    # Step 2: common derivational suffixes
    suffix_map = (
        ("ization", "ize"),
        ("ational", "ate"),
        ("fulness", "ful"),
        ("ousness", "ous"),
        ("iveness", "ive"),
        ("tional", "tion"),
        ("biliti", "ble"),
        ("ication", "ic"),
        ("ation", "ate"),
        ("ator", "ate"),
        ("alism", "al"),
        ("ality", "al"),
        ("ement", ""),
        ("ment", ""),
        ("ness", ""),
        ("able", ""),
        ("ible", ""),
        ("ence", ""),
        ("ance", ""),
        ("izer", "ize"),
        ("ising", "ise"),
        ("izing", "ize"),
        ("iti", ""),
    )
    for suffix, replacement in suffix_map:
        if w.endswith(suffix):
            base = w[: -len(suffix)]
            if len(base) >= 3 and _has_vowel(base):
                w = base + replacement
            break

    # Final cleanup: trailing silent e only for longer stems
    if w.endswith("e") and len(w) > 4 and _has_vowel(w[:-1]):
        if w[:-1].endswith(("at", "bl", "iz")):
            pass
        else:
            w = w[:-1]

    return w


@dataclass(frozen=True, slots=True)
class Token:
    """Single analyzed token with character offsets in the original text."""

    term: str
    raw: str
    position: int
    start: int
    end: int


class Analyzer:
    """Configurable text analyzer for indexing and querying."""

    def __init__(
        self,
        use_stemming: bool = True,
        remove_stopwords: bool = True,
        min_length: int = 2,
        stopwords: Set[str] | None = None,
    ) -> None:
        self.use_stemming = use_stemming
        self.remove_stopwords = remove_stopwords
        self.min_length = min_length
        self.stopwords = stopwords if stopwords is not None else STOPWORDS

    def normalize(self, text: str) -> str:
        """Unicode NFKC normalize and lowercase."""
        return unicodedata.normalize("NFKC", text).lower()

    def _process_token(self, raw_lower: str) -> str | None:
        if len(raw_lower) < self.min_length and raw_lower not in {"c", "r"}:
            return None
        if self.remove_stopwords and raw_lower in self.stopwords:
            return None
        return _stem_word(raw_lower) if self.use_stemming else raw_lower

    def tokenize_with_positions(self, text: str, remove_stopwords: bool | None = None) -> List[Token]:
        """Return analyzed tokens with positional indices and original character spans."""
        if not text:
            return []
        drop_stops = self.remove_stopwords if remove_stopwords is None else remove_stopwords
        tokens: List[Token] = []
        pos = 0
        for match in _TOKEN_RE.finditer(text):
            raw = match.group(0)
            lowered = unicodedata.normalize("NFKC", raw).lower()
            start, end = match.start(), match.end()

            # Check stopword filter respecting override
            if len(lowered) < self.min_length and lowered not in {"c", "r"}:
                continue
            if drop_stops and lowered in self.stopwords:
                continue

            term = _stem_word(lowered) if self.use_stemming else lowered
            tokens.append(Token(term=term, raw=lowered, position=pos, start=start, end=end))
            pos += 1

            # Also emit sub-parts of dotted/hyphenated/slashed tokens for recall
            if any(sep in lowered for sep in (".", "-", "/")):
                parts = re.split(r"[.\-/]+", lowered)
                for part in parts:
                    if len(part) >= self.min_length and not (drop_stops and part in self.stopwords):
                        sub_term = _stem_word(part) if self.use_stemming else part
                        if sub_term != term:
                            tokens.append(
                                Token(term=sub_term, raw=part, position=pos, start=start, end=end)
                            )
                            pos += 1
        return tokens

    def tokenize(self, text: str, remove_stopwords: bool | None = None) -> List[str]:
        """Return stemmed, filtered term strings."""
        return [tok.term for tok in self.tokenize_with_positions(text, remove_stopwords=remove_stopwords)]

    def raw_terms(self, text: str) -> List[str]:
        """Return lowercased unstemmed terms (used for fuzzy dictionary & trie)."""
        if not text:
            return []
        out: List[str] = []
        for match in _TOKEN_RE.finditer(text):
            lowered = unicodedata.normalize("NFKC", match.group(0)).lower()
            if len(lowered) >= 2 and lowered not in self.stopwords:
                out.append(lowered)
        return out
