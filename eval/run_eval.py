"""Ablation, Block-Max WAND pruning, SQ8 quantization & HNSW Pareto benchmarks.

Supports:
- Default bundled seed corpus (``data/seed_papers.jsonl``)
- Any standard **BEIR** dataset directory (``--beir-dir ./scifact``)
- Synthetic stress scaling (``--scale-docs 5000``) to measure WAND block
  pruning, SQ8 RAM savings, and HNSW vs Exact latency on larger N (clearly
  tagged as synthetic stress data when used).
"""

from __future__ import annotations

import argparse
import json
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import numpy as np

from eval.beir_loader import load_beir_dataset
from eval.metrics import mrr_at_k, ndcg_at_k, precision_at_k, recall_at_k
from ingest.arxiv_fetcher import load_jsonl
from strata.engine import SearchEngine
from strata.models import Document

ROOT = Path(__file__).resolve().parent.parent
SEED_PATH = ROOT / "data" / "seed_papers.jsonl"
QUERIES_PATH = ROOT / "eval" / "benchmark_queries.json"
OUT_JSON = ROOT / "eval" / "latest_report.json"
OUT_MD = ROOT / "eval" / "BENCHMARKS.md"

_SYNTH_VOCAB = [
    "distributed", "consensus", "raft", "paxos", "sharding", "replication",
    "transaction", "isolation", "snapshot", "mvcc", "wal", "checkpoint",
    "compaction", "lsm", "btree", "buffer", "cache", "eviction", "lru",
    "kernel", "epoll", "io_uring", "tcp", "quic", "congestion", "latency",
    "throughput", "batch", "pipeline", "scheduler", "compiler", "jit",
    "vector", "quantization", "hnsw", "graph", "centroid", "voronoi",
    "embedding", "transformer", "attention", "softmax", "gradient", "sgd",
    "regularization", "dropout", "inference", "distillation", "pruning",
    "benchmark", "evaluation", "precision", "recall", "ranking", "fusion",
]


def _augment_corpus_synthetic(base_docs: List[Document], target_total: int, seed: int = 42) -> List[Document]:
    """Generate deterministic background noise docs for stress-testing pruning/ANN."""
    if len(base_docs) >= target_total:
        return base_docs
    rng = random.Random(seed)
    out = list(base_docs)
    cats = ["cs.DB", "cs.DS", "cs.OS", "cs.NI", "cs.DC", "cs.LG", "cs.IR", "cs.SE"]
    while len(out) < target_total:
        idx = len(out)
        terms = rng.sample(_SYNTH_VOCAB, k=28)
        title = " ".join(w.capitalize() for w in terms[:5]) + f" Study {idx}"
        body = " ".join(terms) + " " + " ".join(rng.choices(_SYNTH_VOCAB, k=42))
        out.append(
            Document(
                doc_id=f"synth:{idx}",
                title=title,
                body=body,
                categories=[rng.choice(cats)],
                tags=terms[:4],
                source="synthetic",
                year=rng.randint(2015, 2026),
            )
        )
    return out


def run_hnsw_pareto(
    engine: SearchEngine,
    queries: List[dict],
    ef_values: List[int] = [16, 32, 64, 128],
    top_k: int = 10,
) -> List[dict]:
    """Measure Recall@10 vs p95 latency vs QPS across HNSW ``ef_search`` settings."""
    if not engine.vector_index.has_hnsw:
        return []

    exact_sets: List[set] = []
    for qobj in queries:
        ex = engine.vector_index.search(qobj["query"], top_k=top_k, ann_mode="exact")
        exact_sets.append({did for did, _ in ex})

    rows: List[dict] = []
    for ef in ef_values:
        recalls, latencies = [], []
        for qobj, exact_ids in zip(queries, exact_sets):
            t0 = time.perf_counter()
            approx = engine.vector_index.search(
                qobj["query"],
                top_k=top_k,
                ann_mode="hnsw",
                ef_search=ef,
            )
            latencies.append((time.perf_counter() - t0) * 1000.0)
            approx_ids = {did for did, _ in approx}
            if exact_ids:
                recalls.append(len(exact_ids & approx_ids) / len(exact_ids))
        arr = np.asarray(latencies, dtype=np.float64)
        mean_ms = float(np.mean(arr)) if arr.size else 0.0
        rows.append(
            {
                "ef_search": ef,
                "recall_vs_exact@10": round(float(np.mean(recalls)) if recalls else 1.0, 4),
                "p50_ms": round(float(np.percentile(arr, 50)), 2),
                "p95_ms": round(float(np.percentile(arr, 95)), 2),
                "qps": round((1000.0 / mean_ms) if mean_ms > 0 else 0.0, 1),
            }
        )
    return rows


def run_ablation(
    engine: SearchEngine,
    queries: List[dict],
    runs_per_query: int = 3,
    dataset_label: str = "seed",
) -> Dict[str, object]:
    configs = [
        {"label": "BM25F (Exhaustive)", "mode": "bm25", "ann_mode": "exact", "quant": "fp32", "wand": False, "mmr": False},
        {"label": "BM25F (Block-Max WAND · VByte)", "mode": "bm25", "ann_mode": "exact", "quant": "fp32", "wand": True, "mmr": False},
        {"label": "Vector (FP32 Exact)", "mode": "vector", "ann_mode": "exact", "quant": "fp32", "wand": False, "mmr": False},
        {"label": "Vector (SQ8 INT8 Asymmetric)", "mode": "vector", "ann_mode": "exact", "quant": "sq8", "wand": False, "mmr": False},
        {"label": "Vector (IVF ANN)", "mode": "vector", "ann_mode": "ivf", "quant": "fp32", "wand": False, "mmr": False},
        {"label": "Vector (HNSW ANN)", "mode": "vector", "ann_mode": "hnsw", "quant": "fp32", "wand": False, "mmr": False},
        {"label": "Hybrid (BMW + Vector RRF)", "mode": "hybrid", "ann_mode": "hnsw", "quant": "fp32", "wand": True, "mmr": False},
        {"label": "Adaptive Hybrid (Router + HNSW + BMW)", "mode": "adaptive", "ann_mode": "hnsw", "quant": "fp32", "wand": True, "mmr": False},
        {"label": "Adaptive Hybrid + MMR", "mode": "adaptive", "ann_mode": "hnsw", "quant": "fp32", "wand": True, "mmr": True},
        {"label": "Hybrid + Cross-Encoder Rerank (top 25)", "mode": "rerank", "ann_mode": "exact", "quant": "fp32", "wand": True, "mmr": False},
    ]

    results: List[dict] = []
    per_query_details: Dict[str, List[dict]] = {}
    wand_prune_pcts: List[float] = []
    wand_blocks_decoded = 0
    wand_blocks_total = 0

    for cfg in configs:
        ndcgs, mrrs, recalls, precs, latencies = [], [], [], [], []
        q_details = []

        for qobj in queries:
            q_text = qobj["query"]
            qrels: Dict[str, int] = qobj["qrels"]
            rel_set = {did for did, grade in qrels.items() if grade > 0}

            resp = None
            elapsed_list = []
            for _ in range(runs_per_query):
                t0 = time.perf_counter()
                resp = engine.search(
                    query=q_text,
                    mode=cfg["mode"],  # type: ignore[arg-type]
                    page_size=10,
                    ann_mode=cfg["ann_mode"],  # type: ignore[arg-type]
                    quant_mode=cfg["quant"],  # type: ignore[arg-type]
                    use_wand=cfg["wand"],
                    mmr=cfg["mmr"],
                    include_answer=False,
                    spellcheck=False,
                    use_cache=False,
                )
                elapsed_list.append((time.perf_counter() - t0) * 1000.0)

            assert resp is not None
            if cfg["wand"] and cfg["mode"] == "bm25" and resp.wand.get("used_wand"):
                wand_prune_pcts.append(float(resp.wand.get("prune_ratio_pct", 0.0)))
                wand_blocks_decoded += int(resp.wand.get("blocks_decoded", 0))
                wand_blocks_total += int(resp.wand.get("blocks_total", 0))

            ranked = [h.doc_id for h in resp.hits]
            ndcg = ndcg_at_k(ranked, qrels, k=10)
            mrr = mrr_at_k(ranked, rel_set, k=10)
            rec = recall_at_k(ranked, rel_set, k=10)
            prec = precision_at_k(ranked, rel_set, k=5)

            ndcgs.append(ndcg)
            mrrs.append(mrr)
            recalls.append(rec)
            precs.append(prec)
            latencies.extend(elapsed_list)
            q_details.append(
                {
                    "id": qobj["id"],
                    "query": q_text,
                    "ndcg@10": round(ndcg, 4),
                    "mrr@10": round(mrr, 4),
                    "recall@10": round(rec, 4),
                    "top_hit": ranked[0] if ranked else None,
                }
            )

        lat_arr = np.asarray(latencies, dtype=np.float64)
        mean_ms = float(np.mean(lat_arr)) if lat_arr.size else 0.0
        qps = (1000.0 / mean_ms) if mean_ms > 0 else 0.0

        row = {
            "label": cfg["label"],
            "mode": cfg["mode"],
            "ann_mode": cfg["ann_mode"],
            "quant": cfg["quant"],
            "wand": cfg["wand"],
            "mmr": cfg["mmr"],
            "ndcg@10": round(float(np.mean(ndcgs)), 4),
            "mrr@10": round(float(np.mean(mrrs)), 4),
            "recall@10": round(float(np.mean(recalls)), 4),
            "precision@5": round(float(np.mean(precs)), 4),
            "p50_ms": round(float(np.percentile(lat_arr, 50)), 2),
            "p95_ms": round(float(np.percentile(lat_arr, 95)), 2),
            "p99_ms": round(float(np.percentile(lat_arr, 99)), 2),
            "qps": round(qps, 1),
        }
        results.append(row)
        per_query_details[cfg["label"]] = q_details

    pareto = run_hnsw_pareto(engine, queries)
    stats = engine.stats()
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset": dataset_label,
        "corpus_docs": stats.active_docs,
        "vocab_size": stats.vocab_size,
        "total_postings": stats.total_postings,
        "vector_backend": stats.vector_backend,
        "vector_dim": stats.vector_dim,
        "num_queries": len(queries),
        "runs_per_query": runs_per_query,
        "build_time_s": stats.build_time_s,
        "compression": stats.compression,
        "binary_segment": stats.binary_segment,
        "quantization": stats.quantization,
        "wand_summary": {
            "avg_block_prune_pct": round(float(np.mean(wand_prune_pcts)), 1) if wand_prune_pcts else 0.0,
            "blocks_decoded": wand_blocks_decoded,
            "blocks_total": wand_blocks_total,
        },
        "bloom": stats.bloom,
        "hnsw_layers": stats.hnsw_layers,
        "hnsw_pareto": pareto,
        "results": results,
        "per_query": per_query_details,
    }


def render_markdown(report: Dict[str, object]) -> str:
    bseg = report.get("binary_segment") or {}
    quant = report.get("quantization") or {}
    wand = report.get("wand_summary") or {}
    lines = [
        "# Strata Search — Evaluation & Latency Benchmarks",
        "",
        f"- **Generated:** `{report['generated_at']}`",
        f"- **Dataset:** `{report['dataset']}`",
        f"- **Corpus:** `{report['corpus_docs']}` documents (`{report['vocab_size']}` unique terms, `{report['total_postings']}` postings)",
        f"- **Vector backend:** `{report['vector_backend']}` (`dim={report['vector_dim']}`)",
        f"- **Binary VByte segment:** `{bseg.get('doc_id_compression_ratio', 1)}×` doc-ID compression (`{bseg.get('total_blocks', 0)}` blocks, `block_size={bseg.get('block_size', 64)}`)",
        f"- **Block-Max WAND pruning:** `{wand.get('avg_block_prune_pct', 0)}%` avg blocks skipped ({wand.get('blocks_decoded', 0)}/{wand.get('blocks_total', 0)} decoded)",
        f"- **SQ8 Vector Quantization:** `{quant.get('compression_ratio', 1)}×` RAM compression (`{quant.get('ram_saved_pct', 0)}%` saved, reconstruction cosine `{quant.get('reconstruction_cosine', 1)}`)",
        f"- **Queries evaluated:** `{report['num_queries']}` ({report['runs_per_query']}x timed runs each)",
        f"- **Index build time:** `{report['build_time_s']}s`",
        "",
        "| Retrieval Strategy | NDCG@10 | MRR@10 | Recall@10 | P@5 | p50 (ms) | p95 (ms) | p99 (ms) | QPS |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in report["results"]:  # type: ignore[index]
        lines.append(
            f"| {r['label']} | {r['ndcg@10']:.4f} | {r['mrr@10']:.4f} | "
            f"{r['recall@10']:.4f} | {r['precision@5']:.4f} | "
            f"{r['p50_ms']:.2f} | {r['p95_ms']:.2f} | {r['p99_ms']:.2f} | {r['qps']:.1f} |"
        )

    pareto = report.get("hnsw_pareto") or []
    if pareto:
        lines.extend([
            "",
            "### HNSW Pareto Frontier (Recall vs Exact Cosine)",
            "",
            "| ef_search | Recall@10 vs Exact | p50 (ms) | p95 (ms) | QPS |",
            "|---:|---:|---:|---:|---:|",
        ])
        for p in pareto:
            lines.append(
                f"| {p['ef_search']} | {p['recall_vs_exact@10']:.4f} | "
                f"{p['p50_ms']:.2f} | {p['p95_ms']:.2f} | {p['qps']:.1f} |"
            )

    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Strata Search ablation & latency evaluation")
    parser.add_argument("--corpus", type=Path, default=SEED_PATH, help="JSONL corpus path")
    parser.add_argument("--queries", type=Path, default=QUERIES_PATH, help="Benchmark queries JSON")
    parser.add_argument("--beir-dir", type=Path, default=None, help="Optional BEIR dataset directory (corpus.jsonl, queries.jsonl, qrels/test.tsv)")
    parser.add_argument("--beir-split", default="test", help="BEIR qrels split name")
    parser.add_argument("--max-docs", type=int, default=0, help="Cap BEIR corpus size (0 = all)")
    parser.add_argument("--scale-docs", type=int, default=0, help="Synthetically augment corpus up to N docs for WAND/ANN stress test")
    parser.add_argument("--backend", default="auto", choices=["auto", "lsa", "hashed", "sentence-transformers"])
    parser.add_argument("--runs", type=int, default=3, help="Timing iterations per query")
    parser.add_argument("--out-md", type=Path, default=OUT_MD, help="Markdown report path")
    parser.add_argument("--out-json", type=Path, default=OUT_JSON, help="JSON report path")
    args = parser.parse_args()

    if args.beir_dir is not None:
        docs, queries = load_beir_dataset(args.beir_dir, split=args.beir_split, max_docs=args.max_docs)
        dataset_label = f"beir:{args.beir_dir.name}"
    else:
        docs = load_jsonl(args.corpus)
        queries = json.loads(args.queries.read_text(encoding="utf-8"))
        dataset_label = args.corpus.stem

    if args.scale_docs > len(docs):
        docs = _augment_corpus_synthetic(docs, target_total=args.scale_docs)
        dataset_label = f"{dataset_label}+synthetic({len(docs)})"

    engine = SearchEngine(vector_backend=args.backend)
    engine.index_documents(docs)

    report = run_ablation(engine, queries, runs_per_query=args.runs, dataset_label=dataset_label)
    args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    md = render_markdown(report)
    args.out_md.write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
