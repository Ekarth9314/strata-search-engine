# Strata Search — Evaluation & Latency Benchmarks

- **Generated:** `2026-12-21T14:30:33.983185+00:00`
- **Dataset:** `beir:scifact`
- **Corpus:** `5183` documents (`45742` unique terms, `544712` postings)
- **Vector backend:** `lsa-tfidf-svd` (`dim=192`)
- **Binary VByte segment:** `3.2×` doc-ID compression (`50281` blocks, `block_size=64`)
- **Block-Max WAND pruning:** `0.1%` avg blocks skipped (16528/16545 decoded)
- **SQ8 Vector Quantization:** `3.99×` RAM compression (`75.0%` saved, reconstruction cosine `0.99997`)
- **Queries evaluated:** `300` (1x timed runs each)
- **Index build time:** `74.964s`

| Retrieval Strategy | NDCG@10 | MRR@10 | Recall@10 | P@5 | p50 (ms) | p95 (ms) | p99 (ms) | QPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BM25F (Exhaustive) | 0.6982 | 0.6601 | 0.8431 | 0.1647 | 21.58 | 32.16 | 36.75 | 42.2 |
| BM25F (Block-Max WAND · VByte) | 0.6982 | 0.6601 | 0.8431 | 0.1647 | 20.18 | 32.56 | 41.60 | 46.6 |
| Vector (FP32 Exact) | 0.4301 | 0.3828 | 0.6009 | 0.1107 | 31.75 | 38.14 | 42.78 | 31.0 |
| Vector (SQ8 INT8 Asymmetric) | 0.4308 | 0.3828 | 0.6042 | 0.1093 | 32.36 | 40.87 | 44.70 | 30.3 |
| Vector (IVF ANN) | 0.4203 | 0.3748 | 0.5852 | 0.1093 | 29.82 | 36.62 | 41.49 | 32.8 |
| Vector (HNSW ANN) | 0.4301 | 0.3828 | 0.6009 | 0.1107 | 28.55 | 33.89 | 36.13 | 34.5 |
| Hybrid (BMW + Vector RRF) | 0.5632 | 0.5088 | 0.7534 | 0.1400 | 36.71 | 49.01 | 57.13 | 26.4 |
| Adaptive Hybrid (Router + HNSW + BMW) | 0.5274 | 0.4786 | 0.6981 | 0.1353 | 40.94 | 53.22 | 61.34 | 23.8 |
| Adaptive Hybrid + MMR | 0.5342 | 0.4844 | 0.7098 | 0.1340 | 45.61 | 57.57 | 66.90 | 21.5 |

### HNSW Pareto Frontier (Recall vs Exact Cosine)

| ef_search | Recall@10 vs Exact | p50 (ms) | p95 (ms) | QPS |
|---:|---:|---:|---:|---:|
| 16 | 0.9707 | 20.04 | 21.46 | 49.6 |
| 32 | 0.9933 | 20.25 | 25.28 | 49.0 |
| 64 | 0.9977 | 20.72 | 22.37 | 48.0 |
| 128 | 1.0000 | 25.90 | 39.97 | 37.6 |
