"""Positional multi-field inverted index with incremental updates & compaction.

Key data-structure properties:
- Fields indexed separately: ``title``, ``body``, ``tags`` (enables BM25F).
- Positional postings per (field, term): ``{int_doc_id: [pos1, pos2, ...]}``
  so exact phrase search (``"inverted index"``) runs in O(sum of list lengths)
  via sorted-list intersection without re-scanning raw text.
- Incremental deletion uses tombstones (O(1) soft delete), and ``compact()``
  reclaims dead postings and rebuilds dense integer document IDs.
- Persists cleanly to disk as gzipped JSON (no unsafe pickle deserialization).
"""

from __future__ import annotations

import gzip
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple

from strata.bloom import BloomFilter
from strata.models import Document
from strata.tokenizer import Analyzer

FIELDS: Tuple[str, ...] = ("title", "body", "tags")


class InvertedIndex:
    """Multi-field positional inverted index built from scratch."""

    def __init__(self, analyzer: Analyzer | None = None) -> None:
        self.analyzer = analyzer or Analyzer()

        # Dense internal doc ID -> Document (or None if tombstoned)
        self._docs: List[Document | None] = []
        self._external_to_internal: Dict[str, int] = {}
        self._tombstones: Set[int] = set()

        # Per-field positional postings: field -> term -> {internal_id: [positions]}
        self.postings: Dict[str, Dict[str, Dict[int, List[int]]]] = {
            f: defaultdict(dict) for f in FIELDS
        }

        # Per-field document lengths (token count per doc)
        self.doc_lengths: Dict[str, Dict[int, int]] = {f: {} for f in FIELDS}
        self._total_lengths: Dict[str, int] = {f: 0 for f in FIELDS}

        # Document frequency across all active docs (union of fields)
        self.doc_freq: Dict[str, int] = defaultdict(int)
        # Track unique terms per doc for clean DF maintenance on delete/update
        self._doc_unique_terms: Dict[int, Set[str]] = {}

        # Facet inverted maps for O(1) category/source/year filtering
        self.category_docs: Dict[str, Set[int]] = defaultdict(set)
        self.source_docs: Dict[str, Set[int]] = defaultdict(set)
        self.year_docs: Dict[int, Set[int]] = defaultdict(set)

        # Bloom filter for O(k) fast negative term lookups
        self.bloom = BloomFilter(expected_items=25_000, false_positive_rate=0.01)

    def has_term_fast(self, term: str) -> bool:
        """O(k) Bloom-filter check to skip nonexistent terms before posting lookup."""
        return term in self.bloom

    @property
    def active_doc_count(self) -> int:
        return len(self._external_to_internal)

    @property
    def total_slots(self) -> int:
        return len(self._docs)

    @property
    def tombstone_count(self) -> int:
        return len(self._tombstones)

    @property
    def vocab_size(self) -> int:
        return len(self.doc_freq)

    @property
    def total_postings(self) -> int:
        return sum(
            len(posting_map)
            for field_map in self.postings.values()
            for posting_map in field_map.values()
        )

    def avg_doc_length(self, field: str) -> float:
        n = self.active_doc_count
        if n == 0:
            return 0.0
        return self._total_lengths[field] / n

    def avg_doc_lengths(self) -> Dict[str, float]:
        return {f: round(self.avg_doc_length(f), 2) for f in FIELDS}

    def iter_active_docs(self) -> Iterable[Tuple[int, Document]]:
        for doc_id, doc in enumerate(self._docs):
            if doc is not None and doc_id not in self._tombstones:
                yield doc_id, doc

    def get_internal_id(self, external_id: str) -> Optional[int]:
        return self._external_to_internal.get(external_id)

    def get_document(self, external_id: str) -> Optional[Document]:
        internal_id = self._external_to_internal.get(external_id)
        if internal_id is None or internal_id in self._tombstones:
            return None
        return self._docs[internal_id]

    def get_document_by_internal_id(self, internal_id: int) -> Optional[Document]:
        if internal_id < 0 or internal_id >= len(self._docs) or internal_id in self._tombstones:
            return None
        return self._docs[internal_id]

    def is_active(self, internal_id: int) -> bool:
        return (
            0 <= internal_id < len(self._docs)
            and internal_id not in self._tombstones
            and self._docs[internal_id] is not None
        )

    def add_document(self, doc: Document) -> int:
        """Add or update a document incrementally. Returns internal doc ID."""
        # If updating an existing doc_id, tombstone the previous slot first
        if doc.doc_id in self._external_to_internal:
            self.delete_document(doc.doc_id)

        internal_id = len(self._docs)
        self._docs.append(doc)
        self._external_to_internal[doc.doc_id] = internal_id

        field_texts = {
            "title": doc.title,
            "body": doc.body,
            "tags": " ".join(doc.tags + doc.categories + doc.authors),
        }

        unique_terms: Set[str] = set()
        for field in FIELDS:
            tokens = self.analyzer.tokenize_with_positions(field_texts[field])
            self.doc_lengths[field][internal_id] = len(tokens)
            self._total_lengths[field] += len(tokens)

            per_term_pos: Dict[str, List[int]] = defaultdict(list)
            for tok in tokens:
                per_term_pos[tok.term].append(tok.position)
                unique_terms.add(tok.term)

            field_postings = self.postings[field]
            for term, positions in per_term_pos.items():
                field_postings[term][internal_id] = positions

        self._doc_unique_terms[internal_id] = unique_terms
        for term in unique_terms:
            self.doc_freq[term] += 1
            self.bloom.add(term)

        # Update facet maps
        for cat in doc.categories:
            self.category_docs[cat].add(internal_id)
        self.source_docs[doc.source].add(internal_id)
        if doc.year is not None:
            self.year_docs[doc.year].add(internal_id)

        return internal_id

    def delete_document(self, external_id: str) -> bool:
        """Soft-delete a document via tombstone (physical cleanup happens in compact())."""
        internal_id = self._external_to_internal.pop(external_id, None)
        if internal_id is None:
            return False

        doc = self._docs[internal_id]
        self._tombstones.add(internal_id)

        for field in FIELDS:
            length = self.doc_lengths[field].pop(internal_id, 0)
            self._total_lengths[field] -= length

        unique_terms = self._doc_unique_terms.pop(internal_id, set())
        for term in unique_terms:
            new_df = self.doc_freq.get(term, 0) - 1
            if new_df <= 0:
                self.doc_freq.pop(term, None)
            else:
                self.doc_freq[term] = new_df

        if doc is not None:
            for cat in doc.categories:
                bucket = self.category_docs.get(cat)
                if bucket:
                    bucket.discard(internal_id)
                    if not bucket:
                        del self.category_docs[cat]
            s_bucket = self.source_docs.get(doc.source)
            if s_bucket:
                s_bucket.discard(internal_id)
                if not s_bucket:
                    del self.source_docs[doc.source]
            if doc.year is not None:
                y_bucket = self.year_docs.get(doc.year)
                if y_bucket:
                    y_bucket.discard(internal_id)
                    if not y_bucket:
                        del self.year_docs[doc.year]

        return True

    def compact(self) -> int:
        """Physically remove tombstoned documents and rebuild posting lists.

        Returns the number of tombstones reclaimed.
        """
        reclaimed = len(self._tombstones)
        if reclaimed == 0:
            return 0

        surviving = [doc for _, doc in self.iter_active_docs()]
        self.__init__(analyzer=self.analyzer)
        for doc in surviving:
            self.add_document(doc)
        return reclaimed

    def filter_doc_ids(
        self,
        categories: Optional[List[str]] = None,
        source: Optional[str] = None,
        year_min: Optional[int] = None,
        year_max: Optional[int] = None,
    ) -> Optional[Set[int]]:
        """Return matching internal doc IDs for facet filters, or ``None`` if unfiltered."""
        has_filter = bool(categories or source or year_min is not None or year_max is not None)
        if not has_filter:
            return None

        allowed: Optional[Set[int]] = None

        if categories:
            cat_union: Set[int] = set()
            for cat in categories:
                cat_union |= self.category_docs.get(cat, set())
            allowed = cat_union

        if source:
            src_set = set(self.source_docs.get(source, set()))
            allowed = src_set if allowed is None else (allowed & src_set)

        if year_min is not None or year_max is not None:
            year_set: Set[int] = set()
            for yr, ids in self.year_docs.items():
                if year_min is not None and yr < year_min:
                    continue
                if year_max is not None and yr > year_max:
                    continue
                year_set |= ids
            allowed = year_set if allowed is None else (allowed & year_set)

        return allowed if allowed is not None else set()

    def facet_counts(self, doc_ids: Optional[Set[int]] = None) -> Dict[str, Dict[str, int]]:
        """Compute category, source, and year facet counts for a hit set."""
        cats: Dict[str, int] = defaultdict(int)
        sources: Dict[str, int] = defaultdict(int)
        years: Dict[str, int] = defaultdict(int)

        if doc_ids is None:
            for cat, ids in self.category_docs.items():
                if ids:
                    cats[cat] = len(ids)
            for src, ids in self.source_docs.items():
                if ids:
                    sources[src] = len(ids)
            for yr, ids in self.year_docs.items():
                if ids:
                    years[str(yr)] = len(ids)
        else:
            for internal_id in doc_ids:
                doc = self.get_document_by_internal_id(internal_id)
                if doc is None:
                    continue
                for cat in doc.categories:
                    cats[cat] += 1
                sources[doc.source] += 1
                if doc.year is not None:
                    years[str(doc.year)] += 1

        return {
            "categories": dict(sorted(cats.items(), key=lambda kv: (-kv[1], kv[0]))),
            "sources": dict(sorted(sources.items(), key=lambda kv: (-kv[1], kv[0]))),
            "years": dict(sorted(years.items(), key=lambda kv: kv[0], reverse=True)),
        }

    def find_phrase_matches(self, phrase_terms: List[str], field: str) -> Set[int]:
        """Exact phrase search using positional posting intersections."""
        if not phrase_terms:
            return set()
        field_postings = self.postings[field]
        first_map = field_postings.get(phrase_terms[0])
        if not first_map:
            return set()

        # Start with active docs containing the rarest term in the phrase for speed
        candidate_docs = {doc_id for doc_id in first_map if self.is_active(doc_id)}
        for term in phrase_terms[1:]:
            t_map = field_postings.get(term)
            if not t_map:
                return set()
            candidate_docs.intersection_update(t_map.keys())
            if not candidate_docs:
                return set()

        if len(phrase_terms) == 1:
            return candidate_docs

        matched: Set[int] = set()
        for doc_id in candidate_docs:
            # Track shifted positions: a phrase matches if there exists p such that
            # term[i] occurs at position p + i for all i.
            shifted = set(field_postings[phrase_terms[0]][doc_id])
            for offset, term in enumerate(phrase_terms[1:], start=1):
                shifted &= {pos - offset for pos in field_postings[term][doc_id]}
                if not shifted:
                    break
            if shifted:
                matched.add(doc_id)
        return matched

    def save(self, path: Path) -> int:
        """Persist index state as gzipped JSON. Returns file size in bytes."""
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "docs": [doc.model_dump() if doc is not None else None for doc in self._docs],
            "tombstones": sorted(self._tombstones),
            "postings": {
                field: {
                    term: {str(doc_id): pos_list for doc_id, pos_list in doc_map.items()}
                    for term, doc_map in term_map.items()
                }
                for field, term_map in self.postings.items()
            },
        }
        with gzip.open(path, "wt", encoding="utf-8") as fh:
            json.dump(payload, fh, separators=(",", ":"))
        return path.stat().st_size

    @classmethod
    def load(cls, path: Path, analyzer: Analyzer | None = None) -> "InvertedIndex":
        """Load persisted index state from gzipped JSON."""
        idx = cls(analyzer=analyzer)
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            payload = json.load(fh)

        tombstones = set(payload.get("tombstones", []))
        docs_raw = payload.get("docs", [])
        idx._docs = [Document(**d) if d is not None else None for d in docs_raw]
        idx._tombstones = tombstones

        for internal_id, doc in enumerate(idx._docs):
            if doc is not None and internal_id not in tombstones:
                idx._external_to_internal[doc.doc_id] = internal_id
                for cat in doc.categories:
                    idx.category_docs[cat].add(internal_id)
                idx.source_docs[doc.source].add(internal_id)
                if doc.year is not None:
                    idx.year_docs[doc.year].add(internal_id)

        raw_postings = payload.get("postings", {})
        for field in FIELDS:
            f_data = raw_postings.get(field, {})
            field_map = idx.postings[field]
            for term, doc_map in f_data.items():
                parsed_map = {int(k): v for k, v in doc_map.items()}
                field_map[term] = parsed_map
                for doc_id, positions in parsed_map.items():
                    if idx.is_active(doc_id):
                        idx.doc_lengths[field][doc_id] = (
                            idx.doc_lengths[field].get(doc_id, 0) + len(positions)
                        )
                        idx._total_lengths[field] += len(positions)
                        idx._doc_unique_terms.setdefault(doc_id, set()).add(term)

        for unique_terms in idx._doc_unique_terms.values():
            for term in unique_terms:
                idx.doc_freq[term] += 1
                idx.bloom.add(term)

        return idx
