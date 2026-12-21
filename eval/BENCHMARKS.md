# Strata Search — Evaluation & Latency Benchmarks

- **Generated:** `2026-12-21T14:40:37.251669+00:00`
- **Dataset:** `seed_papers`
- **Corpus:** `73` documents (`1843` unique terms, `4341` postings)
- **Vector backend:** `st:BAAI/bge-small-en-v1.5` (`dim=384`)
- **Binary VByte segment:** `4.0×` doc-ID compression (`1844` blocks, `block_size=64`)
- **Block-Max WAND pruning:** `0.0%` avg blocks skipped (126/126 decoded)
- **SQ8 Vector Quantization:** `3.6×` RAM compression (`72.3%` saved, reconstruction cosine `0.99999`)
- **Queries evaluated:** `20` (5x timed runs each)
- **Index build time:** `1.014s`

| Retrieval Strategy | NDCG@10 | MRR@10 | Recall@10 | P@5 | p50 (ms) | p95 (ms) | p99 (ms) | QPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BM25F (Exhaustive) | 0.9459 | 1.0000 | 0.8958 | 0.4400 | 3.79 | 5.26 | 5.52 | 259.5 |
| BM25F (Block-Max WAND · VByte) | 0.9459 | 1.0000 | 0.8958 | 0.4400 | 3.89 | 4.64 | 5.27 | 260.5 |
| Vector (FP32 Exact) | 0.8619 | 0.9000 | 0.8150 | 0.3800 | 17.12 | 24.81 | 28.84 | 53.1 |
| Vector (SQ8 INT8 Asymmetric) | 0.8619 | 0.9000 | 0.8150 | 0.3800 | 17.63 | 31.24 | 44.02 | 50.7 |
| Vector (IVF ANN) | 0.8619 | 0.9000 | 0.8150 | 0.3800 | 17.40 | 31.19 | 32.68 | 49.2 |
| Vector (HNSW ANN) | 0.8619 | 0.9000 | 0.8150 | 0.3800 | 16.57 | 19.29 | 21.12 | 59.5 |
| Hybrid (BMW + Vector RRF) | 0.9311 | 0.9500 | 0.8983 | 0.4600 | 16.75 | 20.25 | 21.51 | 58.2 |
| Adaptive Hybrid (Router + HNSW + BMW) | 0.9084 | 0.9250 | 0.8983 | 0.4400 | 16.86 | 21.04 | 25.04 | 57.7 |
| Adaptive Hybrid + MMR | 0.9140 | 0.9250 | 0.8983 | 0.4400 | 20.24 | 22.07 | 27.15 | 48.6 |
| Hybrid + Cross-Encoder Rerank (top 25) | 0.9421 | 1.0000 | 0.9008 | 0.4300 | 68.97 | 78.27 | 109.20 | 13.4 |

### HNSW Pareto Frontier (Recall vs Exact Cosine)

| ef_search | Recall@10 vs Exact | p50 (ms) | p95 (ms) | QPS |
|---:|---:|---:|---:|---:|
| 16 | 1.0000 | 12.27 | 13.83 | 80.2 |
| 32 | 1.0000 | 12.56 | 13.55 | 79.8 |
| 64 | 1.0000 | 12.84 | 14.12 | 77.6 |
| 128 | 1.0000 | 12.47 | 20.12 | 74.8 |
