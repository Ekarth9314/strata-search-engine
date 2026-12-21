"""Extractive answer with citations.

Picks the most query-relevant, non-redundant sentences from the top-ranked
documents and joins them into a short summary with inline ``[1]``, ``[2]``,
``[3]`` citations. Every sentence is copied from a retrieved document, so
nothing is invented, but the answer is only as good as the retrieval: if the
top documents are off-topic, so is the answer. No API key needed.
"""

from __future__ import annotations

import re
from typing import Callable, Dict, List, Optional, Set

from pydantic import BaseModel, Field

from strata.models import Document
from strata.tokenizer import Analyzer

_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")


class CitationSource(BaseModel):
    index: int
    doc_id: str
    title: str
    url: str = ""
    year: int | None = None


class GroundedAnswer(BaseModel):
    summary: str
    citations: List[CitationSource] = Field(default_factory=list)
    sentences_considered: int = 0
    method: str = "extractive-grounded"
    abstained: bool = False


NOT_ENOUGH_INFO = "Not enough information in the indexed documents to answer this."

# A sentence must cover at least this share of the query's content terms...
MIN_COVERAGE = 0.34
# ...and with a neural scorer, stay within this cosine of the best sentence.
SENTENCE_MARGIN = 0.12


def _abstain(considered: int) -> GroundedAnswer:
    return GroundedAnswer(summary=NOT_ENOUGH_INFO, sentences_considered=considered, abstained=True)


def synthesize_answer(
    query: str,
    ranked_docs: List[Document],
    analyzer: Analyzer,
    max_sentences: int = 3,
    semantic_support: Optional[float] = None,
    min_semantic_support: Optional[float] = None,
    sentence_similarity: Optional[Callable[[str, List[str]], List[float]]] = None,
) -> GroundedAnswer:
    """Build a cited extractive answer from ``ranked_docs``, or abstain.

    The answer abstains when no sentence covers enough of the query's terms
    (``MIN_COVERAGE``) *and* the retrieval itself looks weak: the best
    query-to-document cosine (``semantic_support``) is below
    ``min_semantic_support``. Without a semantic threshold (e.g. LSA
    vectors, which are not calibrated), only the term coverage is used.

    With ``sentence_similarity`` (a neural embedder), sentences are ranked by
    meaning instead of shared words, so "making things up" can pick a
    sentence about hallucination. Sentences much weaker than the best one
    (more than ``SENTENCE_MARGIN`` below it) are left out.
    """
    if not ranked_docs:
        return _abstain(0)

    q_terms = set(analyzer.tokenize(query))
    q_raw = set(analyzer.raw_terms(query))
    if not q_terms and not q_raw:
        return GroundedAnswer(summary="Enter a descriptive query to synthesize an answer.")

    candidates: List[tuple[float, int, str, Set[str], float]] = []
    seen_text: Set[str] = set()

    for doc_rank, doc in enumerate(ranked_docs[:5]):
        sentences = _SENT_SPLIT_RE.split(" ".join(doc.body.split()))
        for sent_idx, sent in enumerate(sentences):
            clean = sent.strip()
            if len(clean) < 40 or len(clean) > 340:
                continue
            key = clean.lower()
            if key in seen_text:
                continue
            seen_text.add(key)

            toks = analyzer.tokenize_with_positions(clean)
            if not toks:
                continue
            s_terms = {t.term for t in toks}
            s_raw = {t.raw for t in toks}

            overlap_terms = len(q_terms & s_terms)
            overlap_raw = len(q_raw & s_raw)
            if sentence_similarity is None and overlap_terms == 0 and overlap_raw == 0:
                continue

            coverage = overlap_terms / max(len(q_terms), 1)
            rank_prior = 1.0 / (1.0 + 0.35 * doc_rank)
            lead_bonus = 0.08 if sent_idx <= 1 else 0.0
            score = (coverage * 2.2 + overlap_raw * 0.25 + lead_bonus) * rank_prior
            candidates.append((score, doc_rank, clean, s_terms, coverage))

    retrieval_is_strong = (
        semantic_support is not None
        and min_semantic_support is not None
        and semantic_support >= min_semantic_support
    )
    if not candidates:
        return _abstain(0)
    if sentence_similarity is not None:
        sims = sentence_similarity(query, [c[2] for c in candidates])
        best_sim = max(sims)
        candidates = [
            (sim + 0.1 * cov, rank, text, terms, cov)
            for (_s, rank, text, terms, cov), sim in zip(candidates, sims)
            if sim >= best_sim - SENTENCE_MARGIN
        ]
    best_coverage = max(c[4] for c in candidates)
    if best_coverage < MIN_COVERAGE and not retrieval_is_strong:
        return _abstain(len(candidates))

    candidates.sort(key=lambda item: item[0], reverse=True)

    # Greedily select diverse, high-scoring sentences (Jaccard overlap <= 0.45)
    picked: List[tuple[int, str]] = []
    picked_sets: List[Set[str]] = []
    used_doc_ranks: Dict[int, int] = {}

    for _score, doc_rank, text, term_set, _cov in candidates:
        if len(picked) >= max_sentences:
            break
        # Encourage citing multiple sources rather than 3 sentences from 1 doc
        if used_doc_ranks.get(doc_rank, 0) >= 2:
            continue
        is_redundant = False
        for prev_set in picked_sets:
            union = len(term_set | prev_set)
            if union > 0 and (len(term_set & prev_set) / union) > 0.45:
                is_redundant = True
                break
        if is_redundant:
            continue
        picked.append((doc_rank, text))
        picked_sets.append(term_set)
        used_doc_ranks[doc_rank] = used_doc_ranks.get(doc_rank, 0) + 1

    # Assign compact sequential citation numbers [1], [2], ...
    doc_to_cit: Dict[int, int] = {}
    citations: List[CitationSource] = []
    summary_parts: List[str] = []

    for doc_rank, text in picked:
        if doc_rank not in doc_to_cit:
            cit_num = len(citations) + 1
            doc_to_cit[doc_rank] = cit_num
            d = ranked_docs[doc_rank]
            citations.append(
                CitationSource(
                    index=cit_num,
                    doc_id=d.doc_id,
                    title=d.title,
                    url=d.url,
                    year=d.year,
                )
            )
        summary_parts.append(f"{text} [{doc_to_cit[doc_rank]}]")

    return GroundedAnswer(
        summary=" ".join(summary_parts),
        citations=citations,
        sentences_considered=len(candidates),
    )
