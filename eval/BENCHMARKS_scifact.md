# Strata Search — Evaluation & Latency Benchmarks

- **Generated:** `2026-12-21T14:39:06.575292+00:00`
- **Dataset:** `beir:scifact`
- **Corpus:** `5183` documents (`45742` unique terms, `544712` postings)
- **Vector backend:** `st:BAAI/bge-small-en-v1.5` (`dim=384`)
- **Binary VByte segment:** `3.2×` doc-ID compression (`50281` blocks, `block_size=64`)
- **Block-Max WAND pruning:** `0.1%` avg blocks skipped (16528/16545 decoded)
- **SQ8 Vector Quantization:** `3.99×` RAM compression (`75.0%` saved, reconstruction cosine `0.99999`)
- **Queries evaluated:** `300` (1x timed runs each)
- **Index build time:** `165.314s`

| Retrieval Strategy | NDCG@10 | MRR@10 | Recall@10 | P@5 | p50 (ms) | p95 (ms) | p99 (ms) | QPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BM25F (Exhaustive) | 0.6982 | 0.6601 | 0.8431 | 0.1647 | 25.39 | 40.14 | 48.34 | 30.0 |
| BM25F (Block-Max WAND · VByte) | 0.6982 | 0.6601 | 0.8431 | 0.1647 | 20.59 | 33.59 | 37.95 | 46.3 |
| Vector (FP32 Exact) | 0.6987 | 0.6664 | 0.8262 | 0.1673 | 30.48 | 42.66 | 50.38 | 31.4 |
| Vector (SQ8 INT8 Asymmetric) | 0.6979 | 0.6643 | 0.8262 | 0.1673 | 34.95 | 44.51 | 47.48 | 28.0 |
| Vector (IVF ANN) | 0.6792 | 0.6491 | 0.7979 | 0.1633 | 32.43 | 43.87 | 51.27 | 30.0 |
| Vector (HNSW ANN) | 0.6988 | 0.6664 | 0.8262 | 0.1673 | 31.97 | 40.16 | 43.59 | 30.5 |
| Hybrid (BMW + Vector RRF) | 0.7252 | 0.6866 | 0.8687 | 0.1747 | 43.76 | 60.43 | 70.63 | 22.2 |
| Adaptive Hybrid (Router + HNSW + BMW) | 0.7185 | 0.6782 | 0.8662 | 0.1733 | 43.70 | 60.47 | 71.04 | 22.1 |
| Adaptive Hybrid + MMR | 0.7168 | 0.6763 | 0.8662 | 0.1733 | 50.52 | 67.29 | 79.84 | 19.2 |
| Hybrid + Cross-Encoder Rerank (top 25) | 0.6567 | 0.6254 | 0.7876 | 0.1607 | 140.02 | 170.86 | 199.02 | 6.9 |

### HNSW Pareto Frontier (Recall vs Exact Cosine)

| ef_search | Recall@10 vs Exact | p50 (ms) | p95 (ms) | QPS |
|---:|---:|---:|---:|---:|
| 16 | 0.9497 | 14.14 | 19.45 | 67.4 |
| 32 | 0.9803 | 15.15 | 18.21 | 65.1 |
| 64 | 0.9950 | 15.28 | 18.83 | 62.9 |
| 128 | 0.9990 | 16.78 | 21.01 | 57.8 |
