"""Typed domain models for Strata Search."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field

SearchMode = Literal["bm25", "vector", "hybrid", "adaptive", "rerank"]
AnnMode = Literal["exact", "ivf", "hnsw"]
QuantMode = Literal["fp32", "sq8"]


class Document(BaseModel):
    """Canonical document stored and indexed by Strata Search."""

    doc_id: str = Field(..., min_length=1, description="Unique document identifier")
    title: str = Field(..., min_length=1, description="Document title")
    body: str = Field(..., description="Abstract or main text content")
    url: str = Field(default="", description="Source URL")
    authors: List[str] = Field(default_factory=list, description="Author names")
    categories: List[str] = Field(default_factory=list, description="Topic / ArXiv categories")
    tags: List[str] = Field(default_factory=list, description="Keywords or tags")
    source: str = Field(default="custom", description="Origin source (arxiv, docs, custom)")
    year: Optional[int] = Field(default=None, description="Publication year")
    published_at: str = Field(default="", description="ISO publication date if available")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Arbitrary extra fields")


class ParsedQuery(BaseModel):
    """Structured representation of a user search query."""

    raw: str
    terms: List[str] = Field(default_factory=list)
    phrases: List[List[str]] = Field(default_factory=list)
    field_terms: Dict[str, List[str]] = Field(default_factory=dict)
    excluded_terms: List[str] = Field(default_factory=list)
    filters: Dict[str, Any] = Field(default_factory=dict)


class ScoreBreakdown(BaseModel):
    """Explainable per-hit ranking score components."""

    final_score: float = 0.0
    bm25_score: float = 0.0
    bm25_rank: Optional[int] = None
    vector_score: float = 0.0
    vector_rank: Optional[int] = None
    rrf_score: float = 0.0
    rerank_score: Optional[float] = None
    phrase_boost: float = 0.0


class SearchHit(BaseModel):
    """Single ranked search result."""

    doc_id: str
    title: str
    title_highlight: str
    snippet: str
    url: str = ""
    authors: List[str] = Field(default_factory=list)
    categories: List[str] = Field(default_factory=list)
    tags: List[str] = Field(default_factory=list)
    source: str = "custom"
    year: Optional[int] = None
    published_at: str = ""
    score: float
    breakdown: ScoreBreakdown


class LatencyBreakdown(BaseModel):
    """Fine-grained query latency measurements in milliseconds."""

    total_ms: float = 0.0
    parse_ms: float = 0.0
    bm25_ms: float = 0.0
    vector_ms: float = 0.0
    fusion_ms: float = 0.0
    snippet_ms: float = 0.0


class SearchResponse(BaseModel):
    """Full response returned by SearchEngine.search()."""

    query: str
    mode: SearchMode
    total_hits: int
    page: int
    page_size: int
    hits: List[SearchHit]
    facets: Dict[str, Dict[str, int]] = Field(default_factory=dict)
    did_you_mean: Optional[str] = None
    corrected_query: Optional[str] = None
    applied_filters: Dict[str, Any] = Field(default_factory=dict)
    latency: LatencyBreakdown = Field(default_factory=LatencyBreakdown)
    vector_backend: str = "none"
    ann_mode: str = "exact"
    quant_mode: str = "fp32"
    query_intent: Optional[str] = None
    expanded_terms: List[str] = Field(default_factory=list)
    cache_hit: bool = False
    mmr_applied: bool = False
    bloom_skips: int = 0
    wand: Dict[str, Any] = Field(default_factory=dict)
    answer: Optional[Dict[str, Any]] = None


class SuggestionItem(BaseModel):
    """Single autocomplete suggestion returned by the prefix trie."""

    text: str
    kind: Literal["title", "tag", "term", "phrase"] = "term"
    score: float = 1.0


class IndexStats(BaseModel):
    """Operational telemetry snapshot for the search index."""

    active_docs: int
    total_slots: int
    tombstones: int
    vocab_size: int
    total_postings: int
    avg_doc_lengths: Dict[str, float]
    index_disk_bytes: int
    vector_backend: str
    vector_dim: int
    vector_ann_mode: str
    hnsw_layers: int = 0
    trie_entries: int
    trigram_keys: int
    queries_served: int
    latency_p50_ms: float
    latency_p95_ms: float
    latency_p99_ms: float
    build_time_s: float
    bloom: Dict[str, Any] = Field(default_factory=dict)
    compression: Dict[str, Any] = Field(default_factory=dict)
    binary_segment: Dict[str, Any] = Field(default_factory=dict)
    quantization: Dict[str, Any] = Field(default_factory=dict)
    cache: Dict[str, Any] = Field(default_factory=dict)
    wal: Dict[str, Any] = Field(default_factory=dict)
