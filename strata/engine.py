"""Unified SearchEngine orchestrating lexical, semantic, hybrid & systems features.

Integrates:
- Custom tech-aware Analyzer + Positional multi-field Inverted Index
- Bloom Filter for O(k) negative term pruning
- Delta + Variable-Byte (VByte) posting-list compression telemetry
- BM25F field-weighted ranking + phrase/field/exclusion DSL
- Dense Vector Store with Exact Cosine, IVF (k-means), and HNSW graph ANN
- Adaptive Query Intent Router (dynamic BM25F vs Vector RRF weights)
- RM3-style Pseudo-Relevance Feedback (PRF) query expansion
- Maximal Marginal Relevance (MMR) diversity reranking
- Grounded Extractive Answer Synthesis with inline [1] [2] citations
- Thread-safe LRU Query Cache with version-based instant write invalidation
- Append-only Write-Ahead Log (WAL) with CRC32 crash-recovery replay
- Prefix Trie autocomplete & Trigram + Damerau-Levenshtein spellcheck
"""

from __future__ import annotations

import json
import re
import time
from collections import deque
from pathlib import Path
from typing import Deque, Dict, List, Optional, Set, Tuple

import numpy as np

from strata.advanced_ranking import mmr_rerank, pseudo_relevance_expand
from strata.answer import synthesize_answer
from strata.binary_postings import BinaryPostingsSegment
from strata.bm25 import BM25FRanker
from strata.cache import LRUQueryCache
from strata.compression import measure_postings_compression
from strata.fusion import (
    FusedCandidate,
    OptionalCrossEncoderReranker,
    reciprocal_rank_fusion,
)
from strata.fuzzy import FuzzyMatcher
from strata.inverted_index import InvertedIndex
from strata.models import (
    AnnMode,
    Document,
    IndexStats,
    LatencyBreakdown,
    ParsedQuery,
    QuantMode,
    ScoreBreakdown,
    SearchHit,
    SearchMode,
    SearchResponse,
    SuggestionItem,
)
from strata.router import route_query
from strata.snippet import extract_snippet, highlight_text
from strata.tokenizer import Analyzer
from strata.trie import PrefixTrie
from strata.vector_index import VectorIndex
from strata.wal import WriteAheadLog

_PHRASE_RE = re.compile(r'"([^"]+)"')
_FIELD_RE = re.compile(r"\b(title|body|tags|cat|category|source|year):(\S+)", re.IGNORECASE)


class SearchEngine:
    """End-to-end hybrid search engine built on custom IR & systems data structures."""

    def __init__(
        self,
        vector_backend: str = "auto",
        vector_dim: int = 192,
        enable_stemming: bool = True,
        rrf_k: int = 60,
        wal_path: Optional[Path] = None,
        cache_size: int = 512,
        cache_ttl_s: float = 300.0,
    ) -> None:
        self.analyzer = Analyzer(use_stemming=enable_stemming)
        self.index = InvertedIndex(analyzer=self.analyzer)
        self.bm25 = BM25FRanker(self.index)
        self.trie = PrefixTrie()
        self.fuzzy = FuzzyMatcher()
        self.vector_index = VectorIndex(backend=vector_backend, dim=vector_dim)
        self.reranker = OptionalCrossEncoderReranker()
        self.cache: LRUQueryCache[SearchResponse] = LRUQueryCache(
            max_size=cache_size,
            ttl_seconds=cache_ttl_s,
        )
        self.wal: Optional[WriteAheadLog] = WriteAheadLog(wal_path) if wal_path else None
        self.rrf_k = rrf_k

        self._latency_samples: Deque[float] = deque(maxlen=1000)
        self._queries_served = 0
        self._build_time_s = 0.0
        self._index_disk_bytes = 0
        self._compression_cache: Dict[str, float | int] = {}

    def index_documents(self, documents: List[Document]) -> float:
        """Bulk-index a corpus and fit vectors, HNSW, IVF, trie, Bloom, and trigrams."""
        t0 = time.perf_counter()
        self.index = InvertedIndex(analyzer=self.analyzer)
        self.bm25 = BM25FRanker(self.index)
        self.trie = PrefixTrie()
        self.fuzzy = FuzzyMatcher()

        active_pairs: List[Tuple[int, Document]] = []
        for doc in documents:
            internal_id = self.index.add_document(doc)
            active_pairs.append((internal_id, doc))
            self._register_aux_structures(doc)

        self.vector_index.fit_documents(active_pairs)
        self.bm25.build_binary_segment()
        self._compression_cache = measure_postings_compression(self.index.postings)
        self.cache.bump_version()
        self._build_time_s = round(time.perf_counter() - t0, 3)
        return self._build_time_s

    def add_document(self, doc: Document, write_wal: bool = True) -> int:
        """Incrementally add/update a document (durable via WAL + instant cache bump)."""
        if write_wal and self.wal is not None:
            self.wal.append("UPSERT", doc=doc)
        internal_id = self.index.add_document(doc)
        self._register_aux_structures(doc)
        self.vector_index.add_document(internal_id, doc)
        # Invalidate compiled binary segment so live writes stay strictly consistent
        self.bm25.attach_binary_segment(None)
        self.cache.bump_version()
        self._compression_cache = {}
        return internal_id

    def delete_document(self, doc_id: str, write_wal: bool = True) -> bool:
        """Soft-delete a document via tombstone across inverted, vector, and HNSW indexes."""
        internal_id = self.index.get_internal_id(doc_id)
        if internal_id is None:
            return False
        if write_wal and self.wal is not None:
            self.wal.append("DELETE", doc_id=doc_id)
        deleted = self.index.delete_document(doc_id)
        if deleted:
            self.vector_index.remove_document(internal_id)
            self.cache.bump_version()
            self._compression_cache = {}
        return deleted

    def compact(self, write_wal: bool = True) -> int:
        """Compact segments by removing tombstoned docs and rebuilding dense structures."""
        reclaimed = self.index.compact()
        if reclaimed > 0:
            if write_wal and self.wal is not None:
                self.wal.append("COMPACT")
            self.bm25 = BM25FRanker(self.index)
            self.trie = PrefixTrie()
            self.fuzzy = FuzzyMatcher()
            active_pairs: List[Tuple[int, Document]] = []
            for internal_id, doc in self.index.iter_active_docs():
                active_pairs.append((internal_id, doc))
                self._register_aux_structures(doc)
            self.vector_index.fit_documents(active_pairs)
            self.bm25.build_binary_segment()
            self._compression_cache = measure_postings_compression(self.index.postings)
            self.cache.bump_version()
        return reclaimed

    def replay_wal(self) -> Tuple[int, int]:
        """Replay committed WAL entries for crash recovery. Returns ``(applied, corrupted)``."""
        if self.wal is None:
            return 0, 0
        entries, corrupted = self.wal.read_entries()
        applied = 0
        for rec in entries:
            op = rec.get("op")
            if op == "UPSERT" and rec.get("doc"):
                self.add_document(Document(**rec["doc"]), write_wal=False)
                applied += 1
            elif op == "DELETE" and rec.get("doc_id"):
                if self.delete_document(str(rec["doc_id"]), write_wal=False):
                    applied += 1
            elif op == "COMPACT":
                self.compact(write_wal=False)
                applied += 1
        return applied, corrupted

    def _register_aux_structures(self, doc: Document) -> None:
        self.trie.insert(doc.title, kind="title", weight=2.5)
        for tag in doc.tags:
            self.trie.insert(tag, kind="tag", weight=2.0)

        title_raw = self.analyzer.raw_terms(doc.title)
        body_raw = self.analyzer.raw_terms(doc.body)

        for term in title_raw:
            self.fuzzy.add_term(term, freq=3)
            self.trie.insert(term, kind="term", weight=1.5)
        for term in body_raw:
            self.fuzzy.add_term(term, freq=1)
            self.trie.insert(term, kind="term", weight=0.4)

        for i in range(len(title_raw) - 1):
            phrase = f"{title_raw[i]} {title_raw[i + 1]}"
            self.trie.insert(phrase, kind="phrase", weight=1.2)

    def parse_query(self, raw_query: str) -> ParsedQuery:
        """Parse phrases (\"...\"), field operators (title:foo), filters, and -exclusions."""
        working = raw_query.strip()
        phrases: List[List[str]] = []
        field_terms: Dict[str, List[str]] = {}
        excluded_terms: List[str] = []
        filters: Dict[str, object] = {}

        for match in _PHRASE_RE.finditer(working):
            phrase_tokens = self.analyzer.tokenize(match.group(1), remove_stopwords=True)
            if phrase_tokens:
                phrases.append(phrase_tokens)
        working = _PHRASE_RE.sub(" ", working)

        def _consume_field(match: re.Match[str]) -> str:
            key = match.group(1).lower()
            val = match.group(2).strip()
            if key in {"cat", "category"}:
                filters.setdefault("categories", []).append(val)
            elif key == "source":
                filters["source"] = val.lower()
            elif key == "year" and val.isdigit():
                filters["year_min"] = int(val)
                filters["year_max"] = int(val)
            else:
                toks = self.analyzer.tokenize(val)
                if toks:
                    field_terms.setdefault(key, []).extend(toks)
            return " "

        working = _FIELD_RE.sub(_consume_field, working)

        remaining_parts: List[str] = []
        for piece in working.split():
            if piece.startswith("-") and len(piece) > 2:
                excluded_terms.extend(self.analyzer.tokenize(piece[1:]))
            else:
                remaining_parts.append(piece)

        terms = self.analyzer.tokenize(" ".join(remaining_parts))
        return ParsedQuery(
            raw=raw_query,
            terms=terms,
            phrases=phrases,
            field_terms=field_terms,
            excluded_terms=excluded_terms,
            filters=filters,
        )

    def _make_cache_key(self, **kwargs: object) -> str:
        return json.dumps(kwargs, sort_keys=True, default=str)

    def search(
        self,
        query: str,
        mode: SearchMode = "adaptive",
        page: int = 1,
        page_size: int = 10,
        categories: Optional[List[str]] = None,
        source: Optional[str] = None,
        year_min: Optional[int] = None,
        year_max: Optional[int] = None,
        use_ann: bool = False,
        ann_mode: AnnMode = "exact",
        quant_mode: QuantMode = "fp32",
        use_wand: bool = True,
        mmr: bool = False,
        expand: bool = False,
        include_answer: bool = True,
        spellcheck: bool = True,
        use_cache: bool = True,
        candidate_depth: int = 100,
    ) -> SearchResponse:
        """Execute a search query with full advanced IR pipeline & telemetry."""
        t_start = time.perf_counter()

        effective_ann: AnnMode = ann_mode
        if use_ann and effective_ann == "exact":
            effective_ann = "ivf"

        cache_key = self._make_cache_key(
            q=query.strip().lower(),
            mode=mode,
            page=page,
            page_size=page_size,
            cats=sorted(categories or []),
            src=source or "",
            ymin=year_min,
            ymax=year_max,
            ann=effective_ann,
            quant=quant_mode,
            wand=use_wand,
            mmr=mmr,
            expand=expand,
            ans=include_answer,
            sc=spellcheck,
        )
        if use_cache:
            cached = self.cache.get(cache_key)
            if cached is not None:
                elapsed_ms = (time.perf_counter() - t_start) * 1000.0
                self._queries_served += 1
                self._latency_samples.append(elapsed_ms)
                return cached.model_copy(
                    update={
                        "cache_hit": True,
                        "latency": LatencyBreakdown(total_ms=round(elapsed_ms, 2)),
                    }
                )

        bloom_before = self.index.bloom.negative_hits

        # 1. Parse query, route intent, merge facet filters
        t0 = time.perf_counter()
        parsed = self.parse_query(query)
        routing = route_query(parsed)
        eff_cats = list(dict.fromkeys((categories or []) + parsed.filters.get("categories", [])))
        eff_source = source or parsed.filters.get("source")
        eff_ymin = year_min if year_min is not None else parsed.filters.get("year_min")
        eff_ymax = year_max if year_max is not None else parsed.filters.get("year_max")
        allowed = self.index.filter_doc_ids(
            categories=eff_cats or None,
            source=eff_source,
            year_min=eff_ymin,
            year_max=eff_ymax,
        )
        parse_ms = (time.perf_counter() - t0) * 1000.0

        # 2. Retrieve lexical (BM25F + Block-Max WAND + Bloom pruning) candidates
        bm25_results: List[Tuple[int, float]] = []
        phrase_bonuses: Dict[int, float] = {}
        bm25_ms = 0.0
        expanded_terms: List[str] = []
        wand_dict: Dict[str, object] = {}
        if mode in {"bm25", "hybrid", "adaptive", "rerank"}:
            t0 = time.perf_counter()
            bm25_results, phrase_bonuses = self.bm25.search(
                parsed,
                top_k=candidate_depth,
                allowed_doc_ids=allowed,
                use_wand=use_wand,
            )
            wand_dict = self.bm25.last_wand_stats.to_dict()
            # Optional RM3-style Pseudo-Relevance Feedback (PRF) query expansion
            if expand and bm25_results:
                top_ids = [did for did, _ in bm25_results[:4]]
                expanded_terms = pseudo_relevance_expand(
                    self.index, self.analyzer, parsed.terms, top_ids, max_expansion_terms=3
                )
                if expanded_terms:
                    ext_terms = list(parsed.terms)
                    for term in expanded_terms:
                        ext_terms.extend(self.analyzer.tokenize(term))
                    expanded_parsed = parsed.model_copy(update={"terms": ext_terms})
                    bm25_results, phrase_bonuses = self.bm25.search(
                        expanded_parsed,
                        top_k=candidate_depth,
                        allowed_doc_ids=allowed,
                        use_wand=use_wand,
                    )
                    wand_dict = self.bm25.last_wand_stats.to_dict()
            bm25_ms = (time.perf_counter() - t0) * 1000.0

        # 3. Retrieve dense semantic vector candidates (Exact / IVF / HNSW, FP32 / SQ8)
        vector_results: List[Tuple[int, float]] = []
        vector_ms = 0.0
        if mode in {"vector", "hybrid", "adaptive", "rerank"}:
            t0 = time.perf_counter()
            semantic_query = " ".join(parsed.raw.replace('"', " ").split())
            if expanded_terms:
                semantic_query = f"{semantic_query} {' '.join(expanded_terms)}"
            vector_results = self.vector_index.search(
                semantic_query,
                top_k=candidate_depth,
                allowed_doc_ids=allowed,
                ann_mode=effective_ann,
                quant_mode=quant_mode,
            )
            vector_ms = (time.perf_counter() - t0) * 1000.0

        # 4. Typo check ("Did you mean?")
        did_you_mean: Optional[str] = None
        if spellcheck and query.strip() and len(bm25_results) < 5:
            did_you_mean = self.fuzzy.correct_query(query, strict=True)
            if did_you_mean and did_you_mean.lower() == query.strip().lower():
                did_you_mean = None

        # No keyword matched at all and the fix is a clear typo: search the
        # corrected spelling instead and say so.
        auto_fix = did_you_mean
        if auto_fix and not bm25_results and mode != "vector":
            corrected = self.search(
                auto_fix,
                mode=mode,
                page=page,
                page_size=page_size,
                categories=categories,
                source=source,
                year_min=year_min,
                year_max=year_max,
                use_ann=use_ann,
                ann_mode=ann_mode,
                quant_mode=quant_mode,
                use_wand=use_wand,
                mmr=mmr,
                expand=expand,
                include_answer=include_answer,
                spellcheck=False,
                use_cache=use_cache,
                candidate_depth=candidate_depth,
            )
            if corrected.hits:
                return corrected.model_copy(
                    update={"query": query, "corrected_query": auto_fix, "did_you_mean": None}
                )

        # 5. Rank fusion (Adaptive intent-weighted RRF or static RRF) + optional MMR / Rerank
        t0 = time.perf_counter()
        if mode == "bm25":
            candidates = [
                FusedCandidate(doc_id=did, final_score=score, bm25_score=score, bm25_rank=rank)
                for rank, (did, score) in enumerate(bm25_results, start=1)
            ]
        elif mode == "vector":
            candidates = [
                FusedCandidate(doc_id=did, final_score=score, vector_score=score, vector_rank=rank)
                for rank, (did, score) in enumerate(vector_results, start=1)
            ]
        else:
            w_bm25 = routing.bm25_weight if mode == "adaptive" else 1.1
            w_vec = routing.vector_weight if mode == "adaptive" else 1.0
            candidates = reciprocal_rank_fusion(
                bm25_results,
                vector_results,
                k=self.rrf_k,
                bm25_weight=w_bm25,
                vector_weight=w_vec,
            )
            if mode == "rerank" and candidates:
                doc_texts = {}
                for c in candidates[:25]:
                    doc = self.index.get_document_by_internal_id(c.doc_id)
                    if doc is not None:
                        doc_texts[c.doc_id] = f"{doc.title}. {doc.body[:600]}"
                candidates = self.reranker.rerank(query, candidates, doc_texts, top_n=25)

        if mmr and len(candidates) > 2:
            doc_vecs = {
                c.doc_id: v
                for c in candidates[:30]
                if (v := self.vector_index.get_vector(c.doc_id)) is not None
            }
            candidates = mmr_rerank(candidates, doc_vecs, lambda_mult=0.72, top_k=25)
        fusion_ms = (time.perf_counter() - t0) * 1000.0

        # 6. Facet counts across matched set
        matched_ids: Set[int] = {c.doc_id for c in candidates}
        facets = self.index.facet_counts(matched_ids if matched_ids else set())

        # 7. Paginate, highlight snippets, and synthesize grounded cited answer
        t0 = time.perf_counter()
        total_hits = len(candidates)
        page = max(1, page)
        page_size = max(1, min(page_size, 50))
        start = (page - 1) * page_size
        page_candidates = candidates[start : start + page_size]

        q_terms_set = set(parsed.terms)
        for p in parsed.phrases:
            q_terms_set.update(p)
        for ft in parsed.field_terms.values():
            q_terms_set.update(ft)
        raw_terms_set = set(self.analyzer.raw_terms(query))

        hits: List[SearchHit] = []
        top_docs_for_answer: List[Document] = []
        answer_scores: List[float] = []
        for idx, cand in enumerate(page_candidates):
            doc = self.index.get_document_by_internal_id(cand.doc_id)
            if doc is None:
                continue
            if idx < 5:
                top_docs_for_answer.append(doc)
                answer_scores.append(cand.vector_score)
            snippet = extract_snippet(
                doc.body,
                analyzer=self.analyzer,
                query_terms=q_terms_set,
                raw_terms=raw_terms_set,
                phrases=parsed.phrases,
            )
            title_hl = highlight_text(doc.title, raw_terms_set | q_terms_set, parsed.phrases)
            hits.append(
                SearchHit(
                    doc_id=doc.doc_id,
                    title=doc.title,
                    title_highlight=title_hl,
                    snippet=snippet,
                    url=doc.url,
                    authors=doc.authors,
                    categories=doc.categories,
                    tags=doc.tags,
                    source=doc.source,
                    year=doc.year,
                    published_at=doc.published_at,
                    score=round(cand.final_score, 5),
                    breakdown=ScoreBreakdown(
                        final_score=round(cand.final_score, 5),
                        bm25_score=round(cand.bm25_score, 4),
                        bm25_rank=cand.bm25_rank,
                        vector_score=round(cand.vector_score, 4),
                        vector_rank=cand.vector_rank,
                        rrf_score=round(cand.rrf_score, 5),
                        rerank_score=round(cand.rerank_score, 4)
                        if cand.rerank_score is not None
                        else None,
                        phrase_boost=round(phrase_bonuses.get(cand.doc_id, 0.0), 4),
                    ),
                )
            )

        answer_payload = None
        if include_answer and page == 1 and top_docs_for_answer:
            min_support = self.vector_index.min_answer_support
            answer_docs = top_docs_for_answer
            scorer = None
            if min_support is not None and vector_results:
                # Calibrated neural model: answer only from documents that are
                # themselves on-topic, and pick sentences by meaning.
                answer_docs = [
                    doc
                    for score, doc in zip(answer_scores, top_docs_for_answer)
                    if score >= min_support
                ]
                scorer = self.vector_index.sentence_similarity
            support = max((c.vector_score for c in page_candidates[:3]), default=0.0)
            answer_payload = synthesize_answer(
                query=query,
                ranked_docs=answer_docs,
                analyzer=self.analyzer,
                max_sentences=3,
                semantic_support=support if vector_results else None,
                min_semantic_support=min_support,
                sentence_similarity=scorer,
            ).model_dump()

        snippet_ms = (time.perf_counter() - t0) * 1000.0
        total_ms = (time.perf_counter() - t_start) * 1000.0
        bloom_skips = max(0, self.index.bloom.negative_hits - bloom_before)

        self._queries_served += 1
        self._latency_samples.append(total_ms)

        applied_filters: Dict[str, object] = {}
        if eff_cats:
            applied_filters["categories"] = eff_cats
        if eff_source:
            applied_filters["source"] = eff_source
        if eff_ymin is not None:
            applied_filters["year_min"] = eff_ymin
        if eff_ymax is not None:
            applied_filters["year_max"] = eff_ymax

        reported_ann = effective_ann
        if effective_ann == "ivf" and not self.vector_index.has_ivf:
            reported_ann = "exact"
        if effective_ann == "hnsw" and not self.vector_index.has_hnsw:
            reported_ann = "exact"

        response = SearchResponse(
            query=query,
            mode=mode,
            total_hits=total_hits,
            page=page,
            page_size=page_size,
            hits=hits,
            facets=facets,
            did_you_mean=did_you_mean,
            applied_filters=applied_filters,
            latency=LatencyBreakdown(
                total_ms=round(total_ms, 2),
                parse_ms=round(parse_ms, 2),
                bm25_ms=round(bm25_ms, 2),
                vector_ms=round(vector_ms, 2),
                fusion_ms=round(fusion_ms, 2),
                snippet_ms=round(snippet_ms, 2),
            ),
            vector_backend=self.vector_index.backend_name,
            ann_mode=reported_ann,
            quant_mode=quant_mode if self.vector_index.sq8.is_fitted else "fp32",
            query_intent=routing.intent,
            expanded_terms=expanded_terms,
            cache_hit=False,
            mmr_applied=mmr,
            bloom_skips=bloom_skips,
            wand=wand_dict,
            answer=answer_payload,
        )
        if use_cache:
            self.cache.set(cache_key, response)
        return response

    def suggest(self, prefix: str, limit: int = 8) -> List[SuggestionItem]:
        """Return weighted prefix autocomplete suggestions from the Trie."""
        return self.trie.suggest(prefix, limit=limit)

    def get_document(self, doc_id: str) -> Optional[Document]:
        """Fetch full document by external doc_id."""
        return self.index.get_document(doc_id)

    def find_similar(self, doc_id: str, top_k: int = 5) -> List[SearchHit]:
        """Find semantically similar documents ('More Like This')."""
        internal_id = self.index.get_internal_id(doc_id)
        if internal_id is None:
            return []
        neighbors = self.vector_index.find_similar(internal_id, top_k=top_k)
        hits: List[SearchHit] = []
        for n_id, sim in neighbors:
            doc = self.index.get_document_by_internal_id(n_id)
            if doc is None:
                continue
            snippet = extract_snippet(doc.body, self.analyzer, set(), set(), window_chars=180)
            hits.append(
                SearchHit(
                    doc_id=doc.doc_id,
                    title=doc.title,
                    title_highlight=doc.title,
                    snippet=snippet,
                    url=doc.url,
                    authors=doc.authors,
                    categories=doc.categories,
                    tags=doc.tags,
                    source=doc.source,
                    year=doc.year,
                    published_at=doc.published_at,
                    score=round(sim, 4),
                    breakdown=ScoreBreakdown(final_score=round(sim, 4), vector_score=round(sim, 4)),
                )
            )
        return hits

    def stats(self) -> IndexStats:
        """Return live operational telemetry for every subsystem."""
        if self._latency_samples:
            arr = np.asarray(self._latency_samples, dtype=np.float64)
            p50 = float(np.percentile(arr, 50))
            p95 = float(np.percentile(arr, 95))
            p99 = float(np.percentile(arr, 99))
        else:
            p50 = p95 = p99 = 0.0

        if not self._compression_cache:
            self._compression_cache = measure_postings_compression(self.index.postings)

        ann_label = "hnsw" if self.vector_index.has_hnsw else ("ivf" if self.vector_index.has_ivf else "exact")
        return IndexStats(
            active_docs=self.index.active_doc_count,
            total_slots=self.index.total_slots,
            tombstones=self.index.tombstone_count,
            vocab_size=self.index.vocab_size,
            total_postings=self.index.total_postings,
            avg_doc_lengths=self.index.avg_doc_lengths(),
            index_disk_bytes=self._index_disk_bytes,
            vector_backend=self.vector_index.backend_name,
            vector_dim=self.vector_index.dim,
            vector_ann_mode=ann_label,
            hnsw_layers=self.vector_index.hnsw.num_layers,
            trie_entries=len(self.trie),
            trigram_keys=self.fuzzy.trigram_count,
            queries_served=self._queries_served,
            latency_p50_ms=round(p50, 2),
            latency_p95_ms=round(p95, 2),
            latency_p99_ms=round(p99, 2),
            build_time_s=self._build_time_s,
            bloom=self.index.bloom.stats(),
            compression=self._compression_cache,
            binary_segment=self.bm25.binary_segment.stats()
            if self.bm25.binary_segment is not None
            else {"enabled": False},
            quantization=self.vector_index.sq8.stats(),
            cache=self.cache.stats(),
            wal=self.wal.stats() if self.wal else {"enabled": False},
        )

    def save(self, directory: Path) -> int:
        """Persist snapshot + binary VByte segment + SQ8 vectors, then truncate WAL."""
        directory.mkdir(parents=True, exist_ok=True)
        idx_bytes = self.index.save(directory / "inverted_index.json.gz")
        if self.bm25.binary_segment is None:
            self.bm25.build_binary_segment()
        assert self.bm25.binary_segment is not None
        bin_bytes = self.bm25.binary_segment.save(directory)
        vec_bytes = self.vector_index.save(directory)
        self._index_disk_bytes = idx_bytes + bin_bytes + vec_bytes
        if self.wal is not None:
            self.wal.truncate()
        return self._index_disk_bytes

    @classmethod
    def load(
        cls,
        directory: Path,
        vector_backend: str = "auto",
        wal_path: Optional[Path] = None,
    ) -> "SearchEngine":
        """Load persisted index, mmap binary VByte segment, fit vectors & replay WAL."""
        engine = cls(vector_backend=vector_backend, wal_path=wal_path)
        idx_path = directory / "inverted_index.json.gz"
        engine.index = InvertedIndex.load(idx_path, analyzer=engine.analyzer)
        seg = BinaryPostingsSegment.load(directory, use_mmap=True)
        engine.bm25 = BM25FRanker(engine.index, binary_segment=seg)
        if engine.bm25.binary_segment is None and engine.index.active_doc_count > 0:
            engine.bm25.build_binary_segment()

        active_pairs: List[Tuple[int, Document]] = []
        for internal_id, doc in engine.index.iter_active_docs():
            active_pairs.append((internal_id, doc))
            engine._register_aux_structures(doc)

        engine.vector_index.fit_documents(active_pairs)
        engine._compression_cache = measure_postings_compression(engine.index.postings)
        if engine.wal is not None:
            engine.replay_wal()

        vec_path = directory / "vectors.npz"
        bin_path = directory / "postings.bin"
        dir_path = directory / "postings_dir.json"
        engine._index_disk_bytes = (
            (idx_path.stat().st_size if idx_path.exists() else 0)
            + (vec_path.stat().st_size if vec_path.exists() else 0)
            + (bin_path.stat().st_size if bin_path.exists() else 0)
            + (dir_path.stat().st_size if dir_path.exists() else 0)
        )
        return engine
