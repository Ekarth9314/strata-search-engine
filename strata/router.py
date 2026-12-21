"""Adaptive Query Intent Router for dynamic BM25F vs. Vector/HNSW weighting.

Production hybrid search engines don't use a single static fusion weight for
every query:
- Exact quoted phrases, field operators, and technical tokens (``c++``, ``http/2``,
  ``mvcc``, acronyms) favor **BM25F**.
- Long natural-language conceptual questions ("how do I reduce hallucinations...")
  favor **dense semantic retrieval**.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from strata.models import ParsedQuery

_CONCEPTUAL_STARTERS = {
    "how", "why", "what", "when", "which", "explain", "compare", "difference",
    "best", "improve", "reduce", "avoid", "design", "prevent", "optimize",
    "without", "versus", "vs", "between",
}
_TECH_ID_RE = re.compile(r"[a-z]+[+\#]{1,2}|[a-z0-9]+[.\-/][a-z0-9]+|\b[A-Z]{2,6}\b|\d{2,}")


@dataclass(frozen=True)
class RoutingDecision:
    intent: str
    bm25_weight: float
    vector_weight: float
    reason: str


def route_query(parsed: ParsedQuery) -> RoutingDecision:
    """Classify query intent and choose optimal RRF fusion weights."""
    raw = parsed.raw.strip()
    words = raw.lower().split()

    if parsed.phrases:
        return RoutingDecision(
            intent="exact_phrase",
            bm25_weight=1.6,
            vector_weight=0.7,
            reason="Quoted phrase prioritizes positional BM25F matching",
        )

    if parsed.field_terms:
        return RoutingDecision(
            intent="field_filter",
            bm25_weight=1.5,
            vector_weight=0.8,
            reason="Explicit field constraint favors lexical BM25F precision",
        )

    has_tech_id = bool(_TECH_ID_RE.search(raw))
    if has_tech_id and len(words) <= 5:
        return RoutingDecision(
            intent="tech_identifier",
            bm25_weight=1.45,
            vector_weight=0.85,
            reason="Technical identifier/acronym rewards exact token match",
        )

    is_question = raw.endswith("?") or any(w in _CONCEPTUAL_STARTERS for w in words[:3])
    if is_question or len(words) >= 6:
        return RoutingDecision(
            intent="conceptual",
            bm25_weight=0.85,
            vector_weight=1.35,
            reason="Natural-language conceptual query boosts semantic retrieval",
        )

    if len(words) <= 2:
        return RoutingDecision(
            intent="short_keyword",
            bm25_weight=1.3,
            vector_weight=0.95,
            reason="Short keyword lookup favors lexical precision",
        )

    return RoutingDecision(
        intent="balanced",
        bm25_weight=1.1,
        vector_weight=1.0,
        reason="Mixed query uses balanced BM25F + vector fusion",
    )
