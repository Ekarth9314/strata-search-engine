"""Query-focused snippet extraction with safe HTML <mark> highlighting."""

from __future__ import annotations

import html
import re
from typing import Iterable, List, Set

from strata.tokenizer import Analyzer


def _build_highlight_regex(terms: Iterable[str], phrases: List[List[str]]) -> re.Pattern[str] | None:
    patterns: List[str] = []
    for phrase in phrases:
        if phrase:
            escaped_phrase = r"\s+".join(re.escape(tok) for tok in phrase)
            patterns.append(escaped_phrase)

    clean_terms = sorted({t for t in terms if len(t) >= 2}, key=len, reverse=True)
    for term in clean_terms:
        # Match full word or inflected suffix (stem-friendly prefix highlight)
        patterns.append(rf"{re.escape(term)}[a-z0-9]*")

    if not patterns:
        return None
    return re.compile(r"\b(" + "|".join(patterns) + r")\b", re.IGNORECASE)


def highlight_text(
    text: str,
    query_terms: Set[str],
    phrases: List[List[str]] | None = None,
) -> str:
    """Escape HTML and wrap matching terms/phrases in ``<mark>`` tags."""
    if not text:
        return ""
    pattern = _build_highlight_regex(query_terms, phrases or [])
    if pattern is None:
        return html.escape(text)

    parts: List[str] = []
    last = 0
    for match in pattern.finditer(text):
        parts.append(html.escape(text[last : match.start()]))
        parts.append(f"<mark>{html.escape(match.group(0))}</mark>")
        last = match.end()
    parts.append(html.escape(text[last:]))
    return "".join(parts)


def extract_snippet(
    body: str,
    analyzer: Analyzer,
    query_terms: Set[str],
    raw_terms: Set[str],
    phrases: List[List[str]] | None = None,
    window_chars: int = 240,
) -> str:
    """Select the highest-density matching window of ``body`` and highlight it."""
    clean_body = " ".join(body.split())
    if not clean_body:
        return ""

    if len(clean_body) <= window_chars:
        return highlight_text(clean_body, raw_terms | query_terms, phrases)

    tokens = analyzer.tokenize_with_positions(clean_body)
    if not tokens or not (query_terms or raw_terms):
        cut = clean_body[:window_chars].rsplit(" ", 1)[0]
        return html.escape(cut) + "…"

    # Collect hit positions weighted by distinctness
    hit_positions = [
        (tok.start, tok.term)
        for tok in tokens
        if tok.term in query_terms or tok.raw in raw_terms
    ]
    if not hit_positions:
        cut = clean_body[:window_chars].rsplit(" ", 1)[0]
        return html.escape(cut) + "…"

    # Sliding window over character spans to maximize unique query terms + total hits
    best_start = 0
    best_score = -1.0
    for start_char, _ in hit_positions:
        win_start = max(0, start_char - window_chars // 4)
        win_end = win_start + window_chars
        window_hits = [term for pos, term in hit_positions if win_start <= pos <= win_end]
        unique = len(set(window_hits))
        score = unique * 3.0 + len(window_hits)
        if score > best_score:
            best_score = score
            best_start = win_start

    win_end = min(len(clean_body), best_start + window_chars)
    # Snap to word boundaries
    if best_start > 0:
        space = clean_body.find(" ", best_start)
        if 0 < space < best_start + 25:
            best_start = space + 1
    if win_end < len(clean_body):
        space = clean_body.rfind(" ", best_start, win_end)
        if space > win_end - 30:
            win_end = space

    excerpt = clean_body[best_start:win_end].strip()
    highlighted = highlight_text(excerpt, raw_terms | query_terms, phrases)
    prefix = "…" if best_start > 0 else ""
    suffix = "…" if win_end < len(clean_body) else ""
    return f"{prefix}{highlighted}{suffix}"
