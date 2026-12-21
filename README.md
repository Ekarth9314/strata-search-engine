# Strata Search

**A hybrid lexical + semantic search engine built from scratch in Python** — combining a custom multi-field positional inverted index, **BM25F**, dense semantic embeddings, **IVF approximate nearest neighbors (k-means)**, **Reciprocal Rank Fusion (RRF)**, a **Prefix Trie** for autocomplete, **trigram + Damerau-Levenshtein** spellchecking, an evaluation harness (`NDCG@10`, `MRR@10`, `Recall@10`, `p50/p95/p99` latency), a **FastAPI** backend, and an interactive dark-mode web UI.

---

## Architecture

```mermaid
flowchart LR
    A["ArXiv API / Local Docs / JSONL"] --> B["Tech-Aware Analyzer\n(tokenize · stopwords · stem)"]
    B --> C["Positional Inverted Index\n(title / body / tags · tombstones)"]
    B --> D["Prefix Trie\n(autocomplete)"]
    B --> E["Trigram Index\n(Damerau-Levenshtein)"]
    A --> F["Vector Index\n(Sentence-Transformers / LSA / Hashed\n+ from-scratch IVF k-means ANN)"]

    Q["User Query\n(phrases · fields · facets · -exclude)"] --> P["Query Parser"]
    P --> C
    P --> E
    P --> F
    C --> R1["BM25F Ranker"]
    F --> R2["Cosine / IVF Search"]
    R1 --> FUSE["Reciprocal Rank Fusion (RRF)\n+ optional Cross-Encoder Rerank"]
    R2 --> FUSE
    FUSE --> SNIP["Snippet Extractor\n& <mark> Highlighting"]
    SNIP --> API["FastAPI REST API\n+ Interactive Web UI"]
```

---

## Key Features Built From Scratch

- **HNSW Graph ANN Index** ([strata/hnsw.py](strata/hnsw.py)): From-scratch multi-layer Hierarchical Navigable Small World proximity graph (`m=16`, `ef_construction=100`, `ef_search=64`, heuristic neighbor pruning, soft deletes) matching exact cosine accuracy at lower tail latency.
- **Bloom Filter** ([strata/bloom.py](strata/bloom.py)): Double-hashed (`blake2b`) bit array rejecting nonexistent query terms in O(k) before posting lookups.
- **Delta + Variable-Byte (VByte) Compression** ([strata/compression.py](strata/compression.py)): Lucene-style gap + 7-bit varint encoding of sorted doc IDs and positions with live compression telemetry (`4.0×`, 75% saved on seed corpus).
- **Write-Ahead Log (WAL) & Crash Recovery** ([strata/wal.py](strata/wal.py)): Append-only JSONL mutation log with CRC32 checksums per record, torn-write detection, replay on startup, and snapshot checkpointing (`POST /api/index/checkpoint`).
- **LRU Query Cache** ([strata/cache.py](strata/cache.py)): Thread-safe O(1) cache with TTL expiry and instant index-version invalidation on every upsert, delete, or compact.
- **Adaptive Query Intent Router** ([strata/router.py](strata/router.py)): Dynamically classifies queries (`exact_phrase`, `field_filter`, `tech_identifier`, `conceptual`, `short_keyword`) and tunes BM25F vs. Vector/HNSW RRF weights automatically.
- **MMR Diversity & PRF Query Expansion** ([strata/advanced_ranking.py](strata/advanced_ranking.py)): Maximal Marginal Relevance reranking to diversify top hits and RM3-inspired Pseudo-Relevance Feedback (`expand=true`) to pull high-IDF co-occurring terms.
- **Extractive cited answers that can say "not enough information"** ([strata/answer.py](strata/answer.py)): Quotes the most relevant sentences from the top results with inline `[1]`, `[2]`, `[3]` citations; it never writes new text. With the neural model, sentences are chosen by meaning, only documents above a calibrated cosine cut-off (0.58, from [eval/calibrate_answer.py](eval/calibrate_answer.py)) are used, and off-topic questions get "Not enough information" instead of a confident wrong answer.
- **Block-Max WAND over a binary VByte segment** ([strata/wand.py](strata/wand.py), [strata/binary_postings.py](strata/binary_postings.py)): Delta + VByte postings in `postings.bin`, read through `mmap`, with per-block score upper bounds so whole blocks can be skipped without changing the top-k.
- **SQ8 vector quantization** ([strata/quantization.py](strata/quantization.py)): Per-dimension INT8 storage with an FP32 query (asymmetric dot product), about 4x less vector memory.
- **Custom Tech-Aware Analyzer** ([strata/tokenizer.py](strata/tokenizer.py)): Unicode NFKC normalization, regex tokenization that preserves technical terms (`c++`, `node.js`, `http/2`, `gpt-4`), stopword filtering, and a Porter-style suffix stemmer.
- **Positional Multi-Field Inverted Index** ([strata/inverted_index.py](strata/inverted_index.py)): Separate postings for `title`, `body`, and `tags` with exact token positions for `"exact phrase"` matching, O(1) facet filtering maps, **soft-delete tombstones**, **segment compaction**, and gzipped JSON disk persistence.
- **BM25F Ranker** ([strata/bm25.py](strata/bm25.py)): Robertson-Zaragoza field-weighted BM25 (`title` > `tags` > `body`) with exact phrase bonuses, field-scoped queries (`title:transformer`), and negated terms (`-survey`).
- **Dense Vector Index + From-Scratch IVF ANN** ([strata/vector_index.py](strata/vector_index.py)): Plug-and-play embedder: `BAAI/bge-small-en-v1.5` via sentence-transformers (default when installed, GPU if available, query instruction prefix) → `scikit-learn` TF-IDF + TruncatedSVD LSA → pure-NumPy hashed projections. Supports both exact cosine similarity and k-means Voronoi **IVF** approximate nearest neighbors, plus `"More Like This"` document similarity.
- **Rank Fusion & Optional Reranking** ([strata/fusion.py](strata/fusion.py)): Parameter-free **Reciprocal Rank Fusion (RRF)** (`1 / (k + rank)`), linear hybrid fusion, and an optional `ms-marco-MiniLM-L6-v2` cross-encoder rerank of the top 25 (`mode=rerank`; it did not help on SciFact, see Benchmarks).
- **Autocomplete & Typo Tolerance** ([strata/trie.py](strata/trie.py), [strata/fuzzy.py](strata/fuzzy.py)): Weighted Prefix Trie for sub-millisecond suggestions and a character trigram index paired with optimal-string-alignment **Damerau-Levenshtein** distance for `"Did you mean?"`. When nothing matches and the fix is a clear one-letter typo on a 5+ letter word, the corrected query is searched automatically ("Showing results for ..."); real words like "cake" are never silently changed.
- **Explainable Scoring & Snippet Highlighting** ([strata/snippet.py](strata/snippet.py)): Sliding-window snippet extraction with safe HTML `<mark>` highlighting and per-hit breakdowns (`bm25_score`, `vector_score`, `rrf_score`, `phrase_boost`, and per-stage latency in ms).
- **Live Ingestion & ArXiv Fetcher** ([ingest/arxiv_fetcher.py](ingest/arxiv_fetcher.py), [ingest/docs_loader.py](ingest/docs_loader.py)): Pulls real CS papers from the public ArXiv Atom API and indexes local Markdown/RST docs with heading-level splitting.
- **IR Evaluation & Latency Suite** ([eval/metrics.py](eval/metrics.py), [eval/run_eval.py](eval/run_eval.py)): Implements `NDCG@10`, `MRR@10`, `Recall@10`, and `Precision@5` from scratch and outputs ablation tables comparing `BM25F` vs `Vector (Exact)` vs `Vector (IVF)` vs `Hybrid (RRF)`.

---

## Benchmarks

### BEIR SciFact (public benchmark)

5,183 scientific abstracts, 300 test questions with expert relevance labels. Embeddings `BAAI/bge-small-en-v1.5` on a GTX 1650, one timed run per query. Full report: [eval/BENCHMARKS_scifact.md](eval/BENCHMARKS_scifact.md); the earlier LSA run is in [eval/BENCHMARKS_scifact_lsa.md](eval/BENCHMARKS_scifact_lsa.md).

| Retrieval Strategy | NDCG@10 | Recall@10 | p50 (ms) |
|---|---:|---:|---:|
| BM25F (keywords only) | 0.698 | 0.843 | 21 |
| Vector, bge-small (exact) | 0.699 | 0.826 | 30 |
| Vector, bge-small (HNSW, `ef_search=64`) | 0.699 | 0.826 | 32 |
| **Hybrid BM25F + bge-small (RRF)** | **0.725** | **0.869** | 44 |
| Hybrid + cross-encoder rerank (top 25) | 0.657 | 0.788 | 140 |
| Hybrid with the old LSA vectors | 0.563 | 0.753 | 37 |

What this shows:
- Combining keywords and meaning beats either alone: +3.9% NDCG@10 over BM25F.
- The old LSA "semantic" vectors made the hybrid *worse* than keywords alone (0.563); a real embedding model fixes that.
- The general-purpose MS MARCO cross-encoder hurts on scientific claims, so reranking stays off by default.
- SQ8 vectors score within 0.001 NDCG of FP32 at 4x less memory; HNSW reaches 0.995 recall of exact search at `ef_search=64` on this corpus.
- At the 100-candidate depth the hybrid pipeline uses, Block-Max WAND skips almost nothing (0.1% of blocks).

### Seed corpus (smoke test)

73 short documents (38 arXiv paper summaries + 35 notes on classic systems/IR papers) and 20 queries written for this project, 5 timed runs each, bge-small embeddings. Full report: [eval/BENCHMARKS.md](eval/BENCHMARKS.md).

| Retrieval Strategy | NDCG@10 | Recall@10 | p50 (ms) |
|---|---:|---:|---:|
| BM25F | 0.946 | 0.896 | 3.8 |
| Vector (bge-small) | 0.862 | 0.815 | 17 |
| Hybrid (RRF) | 0.931 | 0.898 | 17 |
| Hybrid + rerank | 0.942 | 0.901 | 69 |

These queries were written by hand alongside the documents and share a lot of their wording, which favours keyword search; treat this as a check that nothing is broken, not as an accuracy result.

### 2,000-document stress test

The 73 documents plus generated filler, LSA vectors ([eval/BENCHMARKS_stress_2000.md](eval/BENCHMARKS_stress_2000.md)):
- SQ8 cuts vector memory 3.98x (74.9%) with reconstruction cosine 0.99998; VByte stores doc IDs 3.87x smaller.
- Block-Max WAND on top-10 BM25 lookups skips 38.9% of blocks and 93.5% of candidate documents with an identical top-10. At the 100-candidate depth used for fusion it skips none.
- HNSW at `ef_search=64` reaches 0.80 recall against exact search here; 0.95 needs `ef_search=128`.

### Reproduce

```bash
# SciFact (download once: https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip -> data/beir/)
python -m eval.run_eval --backend sentence-transformers --runs 1 --beir-dir data/beir/scifact \
    --out-md eval/BENCHMARKS_scifact.md --out-json eval/report_scifact.json
# Seed corpus
python -m eval.run_eval --backend sentence-transformers --runs 5
# Answer cut-off calibration
python -m eval.calibrate_answer
```

---

## Quick Start

```bash
# 1. Create virtual environment & install dependencies
uv venv --python 3.12 .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
uv pip install -e ".[dev,lsa]"

# Recommended: neural embeddings (bge-small) and the optional reranker.
# Install PyTorch for your machine first (CPU or CUDA), then:
uv pip install -e ".[semantic]"

# 2. Run tests
pytest -v

# 3. Run offline ablation & latency benchmarks (populates the Benchmarks tab!)
python -m eval.run_eval --runs 5

# 4. Launch the FastAPI server + interactive Web UI
python -m api.main
# Open http://localhost:8000
# API Docs: http://localhost:8000/docs
```

### Scale Up to Thousands of Real ArXiv Papers

```bash
# Fetch 500 real CS papers per category (~3,500 unique papers)
python -m ingest.cli fetch-arxiv --per-cat 500

# Build and persist the compressed index to data/index/
python -m ingest.cli build-index

# Optionally also index any local folder of Markdown docs:
python -m ingest.cli build-index --docs-dir ./path/to/docs
```

### Docker

```bash
docker build -t strata-search .
docker run -p 8000:8000 strata-search
```

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/search?q=...&mode=hybrid&ann=false` | Hybrid / BM25F / Vector / Rerank search with facets & latency breakdown |
| `GET` | `/api/suggest?q=...` | Prefix Trie autocomplete suggestions |
| `GET` | `/api/facets` | Available category, source, and year facets |
| `GET` | `/api/docs/{doc_id}` | Full document + `"More Like This"` vector neighbors |
| `POST` | `/api/docs` | Incremental live document upsert |
| `DELETE` | `/api/docs/{doc_id}` | Soft delete (tombstone) |
| `POST` | `/api/index/compact` | Compact tombstoned slots & rebuild postings |
| `GET` | `/api/stats` | Index size, vocabulary, postings, tombstones, p50/p95/p99 latency |
| `GET` | `/api/eval` | Latest ablation benchmark report JSON |
| `GET` | `/api/health` | Liveness & active document count |

---

## License

MIT, see [LICENSE](LICENSE).
