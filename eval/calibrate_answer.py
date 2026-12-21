"""Pick the cosine cut-off below which the answer box says "not enough information".

On-topic queries are the 20 labelled benchmark queries; off-topic queries are
everyday questions the seed corpus cannot answer. For each query we take the
best query-to-document cosine and report how well each threshold separates
the two groups.

Usage:
    python -m eval.calibrate_answer
"""

from __future__ import annotations

import json

import numpy as np

from eval.run_eval import QUERIES_PATH, SEED_PATH, load_jsonl
from strata.engine import SearchEngine

OFF_TOPIC = [
    "recipe for chocolate cake",
    "best football team in europe",
    "how to train a puppy to sit",
    "cheap flights to goa in december",
    "symptoms of the common cold",
    "who won the cricket world cup",
    "how to grow tomatoes on a balcony",
    "best budget smartphone this year",
    "how to tie a tie",
    "meaning of a dream about snakes",
    "history of the roman empire",
    "how to remove a coffee stain",
    "yoga poses for back pain",
    "how to change a car tyre",
    "lyrics of a famous love song",
    "what is the capital of australia",
    "how to make masala chai",
    "tips for a job interview outfit",
    "how long to boil an egg",
    "best time to visit kashmir",
]


def best_cosine(engine: SearchEngine, query: str) -> float:
    hits = engine.vector_index.search(query, top_k=1)
    return hits[0][1] if hits else 0.0


def main() -> None:
    engine = SearchEngine(vector_backend="sentence-transformers")
    engine.index_documents(load_jsonl(SEED_PATH))
    on_topic = [q["query"] for q in json.loads(QUERIES_PATH.read_text(encoding="utf-8"))]

    on = np.array([best_cosine(engine, q) for q in on_topic])
    off = np.array([best_cosine(engine, q) for q in OFF_TOPIC])
    print(f"model: {engine.vector_index.backend_name}")
    print(f"on-topic  (n={len(on)}): min {on.min():.3f}  median {np.median(on):.3f}  max {on.max():.3f}")
    print(f"off-topic (n={len(off)}): min {off.min():.3f}  median {np.median(off):.3f}  max {off.max():.3f}")
    print("\nthreshold  on-topic kept  off-topic rejected  accuracy")
    best = (0.0, 0.0)
    for t in np.arange(0.40, 0.76, 0.02):
        kept = float((on >= t).mean())
        rejected = float((off < t).mean())
        acc = (kept * len(on) + rejected * len(off)) / (len(on) + len(off))
        print(f"  {t:.2f}        {kept:6.0%}            {rejected:6.0%}        {acc:6.1%}")
        if acc > best[1]:
            best = (float(t), acc)
    print(f"\nbest threshold: {best[0]:.2f} ({best[1]:.1%} of queries classified correctly)")


if __name__ == "__main__":
    main()
