"""CLI for fetching ArXiv papers, indexing local docs, and building disk indexes."""

from __future__ import annotations

import argparse
from pathlib import Path

from ingest.arxiv_fetcher import DEFAULT_CATEGORIES, fetch_arxiv_papers, load_jsonl, save_jsonl
from ingest.docs_loader import load_docs_from_directory
from strata.engine import SearchEngine

ROOT = Path(__file__).resolve().parent.parent
SEED_PATH = ROOT / "data" / "seed_papers.jsonl"
ARXIV_PATH = ROOT / "data" / "arxiv_papers.jsonl"
INDEX_DIR = ROOT / "data" / "index"


def main() -> None:
    parser = argparse.ArgumentParser(description="Strata Search ingestion CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_fetch = sub.add_parser("fetch-arxiv", help="Fetch real CS papers from the ArXiv API")
    p_fetch.add_argument("--per-cat", type=int, default=100, help="Papers per category")
    p_fetch.add_argument(
        "--categories",
        nargs="+",
        default=DEFAULT_CATEGORIES,
        help="ArXiv category codes",
    )
    p_fetch.add_argument("--out", type=Path, default=ARXIV_PATH, help="Output JSONL path")
    p_fetch.add_argument("--delay", type=float, default=3.0, help="Seconds between requests")

    p_build = sub.add_parser("build-index", help="Build and persist the Strata search index")
    p_build.add_argument("--input", type=Path, default=None, help="JSONL corpus path")
    p_build.add_argument("--docs-dir", type=Path, default=None, help="Optional local docs directory")
    p_build.add_argument("--out-dir", type=Path, default=INDEX_DIR, help="Output index directory")
    p_build.add_argument("--backend", default="auto", choices=["auto", "lsa", "hashed", "sentence-transformers"])

    args = parser.parse_args()

    if args.command == "fetch-arxiv":
        docs = fetch_arxiv_papers(
            categories=args.categories,
            per_category=args.per_cat,
            delay_seconds=args.delay,
        )
        count = save_jsonl(docs, args.out)
        print(f"Saved {count} unique ArXiv papers to {args.out}")
        return

    if args.command == "build-index":
        corpus = []
        source_path = args.input or (ARXIV_PATH if ARXIV_PATH.exists() else SEED_PATH)
        if source_path.exists():
            corpus.extend(load_jsonl(source_path))
            print(f"Loaded {len(corpus)} documents from {source_path}")
        if args.docs_dir:
            extra = load_docs_from_directory(args.docs_dir)
            corpus.extend(extra)
            print(f"Loaded {len(extra)} doc sections from {args.docs_dir}")

        if not corpus:
            raise SystemExit("No documents found to index.")

        engine = SearchEngine(vector_backend=args.backend)
        elapsed = engine.index_documents(corpus)
        disk_bytes = engine.save(args.out_dir)
        stats = engine.stats()
        print(
            f"Built index in {elapsed:.2f}s | docs={stats.active_docs} "
            f"vocab={stats.vocab_size} postings={stats.total_postings} "
            f"backend={stats.vector_backend} disk={disk_bytes / 1024:.1f} KB"
        )


if __name__ == "__main__":
    main()
