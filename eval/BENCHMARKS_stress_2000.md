# Strata Search — Evaluation & Latency Benchmarks

- **Generated:** `2026-12-21T12:56:09.615623+00:00`
- **Dataset:** `seed_papers+synthetic(2000)`
- **Corpus:** `2000` documents (`3783` unique terms, `115063` postings)
- **Vector backend:** `lsa-tfidf-svd` (`dim=192`)
- **Binary VByte segment:** `3.87×` doc-ID compression (`5183` blocks, `block_size=64`)
- **Block-Max WAND pruning:** `0.0%` avg blocks skipped (562/562 decoded)
- **SQ8 Vector Quantization:** `3.98×` RAM compression (`74.9%` saved, reconstruction cosine `0.99998`)
- **Queries evaluated:** `20` (3x timed runs each)
- **Index build time:** `38.777s`

| Retrieval Strategy | NDCG@10 | MRR@10 | Recall@10 | P@5 | p50 (ms) | p95 (ms) | p99 (ms) | QPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BM25F (Exhaustive) | 0.9368 | 1.0000 | 0.8792 | 0.3900 | 7.44 | 13.33 | 50.05 | 113.3 |
| BM25F (Block-Max WAND · VByte) | 0.9368 | 1.0000 | 0.8792 | 0.3900 | 8.36 | 14.40 | 14.93 | 129.2 |
| Vector (FP32 Exact) | 0.8284 | 0.9000 | 0.7983 | 0.4000 | 13.10 | 14.00 | 14.17 | 75.3 |
| Vector (SQ8 INT8 Asymmetric) | 0.8294 | 0.9000 | 0.8083 | 0.4000 | 13.89 | 18.54 | 22.25 | 69.2 |
| Vector (IVF ANN) | 0.8284 | 0.9000 | 0.7983 | 0.4000 | 13.51 | 16.23 | 17.99 | 72.6 |
| Vector (HNSW ANN) | 0.7334 | 0.8000 | 0.7233 | 0.3700 | 15.53 | 25.70 | 27.70 | 59.1 |
| Hybrid (BMW + Vector RRF) | 0.9033 | 0.9750 | 0.8958 | 0.4300 | 20.53 | 27.97 | 29.83 | 48.0 |
| Adaptive Hybrid (Router + HNSW + BMW) | 0.8026 | 0.8750 | 0.7958 | 0.3900 | 19.74 | 24.72 | 26.13 | 50.9 |
| Adaptive Hybrid + MMR | 0.8138 | 0.8750 | 0.8125 | 0.4000 | 23.96 | 32.43 | 35.69 | 40.9 |

### HNSW Pareto Frontier (Recall vs Exact Cosine)

| ef_search | Recall@10 vs Exact | p50 (ms) | p95 (ms) | QPS |
|---:|---:|---:|---:|---:|
| 16 | 0.4950 | 9.98 | 10.80 | 99.2 |
| 32 | 0.5950 | 10.47 | 11.02 | 96.5 |
| 64 | 0.8000 | 10.66 | 12.18 | 93.1 |
| 128 | 0.9500 | 11.71 | 12.28 | 84.9 |
