"""Comprehensive unit & integration tests for Strata Search."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api.main import app, set_engine
from eval.metrics import mrr_at_k, ndcg_at_k, precision_at_k, recall_at_k
from ingest.arxiv_fetcher import load_jsonl
from strata.bloom import BloomFilter
from strata.cache import LRUQueryCache
from strata.compression import decode_sorted_gaps, encode_sorted_gaps, measure_postings_compression
from strata.engine import SearchEngine
from strata.fuzzy import FuzzyMatcher, damerau_levenshtein
from strata.hnsw import HNSWIndex
from strata.models import Document
from strata.tokenizer import Analyzer
from strata.trie import PrefixTrie
from strata.wal import WriteAheadLog

SEED_PATH = Path(__file__).resolve().parent.parent / "data" / "seed_papers.jsonl"


@pytest.fixture()
def sample_docs() -> list[Document]:
    return [
        Document(
            doc_id="d1",
            title="Attention Mechanisms in Modern Transformers",
            body="Self-attention replaces recurrence in sequence modeling with parallel multi-head attention.",
            categories=["cs.CL", "cs.LG"],
            tags=["transformer", "attention"],
            source="arxiv",
            year=2023,
        ),
        Document(
            doc_id="d2",
            title="Apache Lucene Inverted Index Internals",
            body="Lucene builds an immutable inverted index with delta-encoded postings and fast phrase search.",
            categories=["cs.IR"],
            tags=["lucene", "inverted-index"],
            source="docs",
            year=2024,
        ),
        Document(
            doc_id="d3",
            title="High Performance C++ and Node.js Services",
            body="Combining C++ SIMD inverted index kernels with a Node.js event loop gateway yields low latency.",
            categories=["cs.SE"],
            tags=["c++", "node.js", "http/2"],
            source="docs",
            year=2024,
        ),
        Document(
            doc_id="d4",
            title="Survey of Retrieval Systems",
            body="A broad overview comparing inverted index lookup, dense vector retrieval, and hybrid reranking.",
            categories=["cs.IR"],
            tags=["survey", "retrieval"],
            source="arxiv",
            year=2022,
        ),
    ]


@pytest.fixture()
def engine(sample_docs: list[Document]) -> SearchEngine:
    eng = SearchEngine(vector_backend="hashed", vector_dim=128)
    eng.index_documents(sample_docs)
    return eng


def test_analyzer_preserves_technical_tokens():
    analyzer = Analyzer()
    tokens = analyzer.tokenize("Building C++ engines with Node.js and HTTP/2 for retrieval.")
    assert "c++" in tokens
    assert "node.js" in tokens
    assert "node" in tokens
    assert "http/2" in tokens
    # Morphological variants stem identically
    assert analyzer.tokenize("retrieving") == analyzer.tokenize("retrieved")


def test_phrase_search_uses_positional_postings(engine: SearchEngine):
    resp = engine.search('"inverted index"', mode="bm25")
    hit_ids = [h.doc_id for h in resp.hits]
    assert "d2" in hit_ids
    assert "d1" not in hit_ids


def test_field_query_and_exclusion_operator(engine: SearchEngine):
    resp = engine.search("title:attention", mode="bm25")
    assert [h.doc_id for h in resp.hits] == ["d1"]

    excluded = engine.search("inverted index -survey", mode="bm25")
    assert "d4" not in [h.doc_id for h in excluded.hits]
    assert "d2" in [h.doc_id for h in excluded.hits]


def test_facet_filters_narrow_results(engine: SearchEngine):
    resp = engine.search("index", mode="bm25", categories=["cs.SE"])
    assert [h.doc_id for h in resp.hits] == ["d3"]

    resp_year = engine.search("attention", mode="bm25", year_min=2023)
    assert len(resp_year.hits) == 1
    assert resp_year.hits[0].doc_id == "d1"


def test_incremental_upsert_delete_and_compact(engine: SearchEngine):
    new_doc = Document(
        doc_id="d5",
        title="Zero-Copy io_uring Networking",
        body="Asynchronous ring buffers accelerate Linux disk and socket IO in search engines.",
        categories=["cs.OS"],
        tags=["io_uring", "linux"],
        source="custom",
        year=2025,
    )
    engine.add_document(new_doc)
    assert engine.index.active_doc_count == 5
    found = engine.search("io_uring ring buffers", mode="hybrid")
    assert found.hits[0].doc_id == "d5"

    # Soft delete creates tombstone and hides doc immediately
    assert engine.delete_document("d5") is True
    assert engine.index.tombstone_count == 1
    assert engine.get_document("d5") is None
    after_del = engine.search("io_uring ring buffers", mode="hybrid")
    assert "d5" not in [h.doc_id for h in after_del.hits]

    # Compaction reclaims tombstones
    reclaimed = engine.compact()
    assert reclaimed == 1
    assert engine.index.tombstone_count == 0
    assert engine.index.active_doc_count == 4


def test_persistence_roundtrip(engine: SearchEngine, tmp_path: Path):
    engine.save(tmp_path / "idx")
    loaded = SearchEngine.load(tmp_path / "idx", vector_backend="hashed")
    assert loaded.index.active_doc_count == 4
    res = loaded.search('"inverted index"', mode="hybrid")
    assert res.hits
    assert res.hits[0].doc_id in {"d2", "d3"}


def test_prefix_trie_autocomplete():
    trie = PrefixTrie()
    trie.insert("Transformer Architecture", kind="title", weight=3.0)
    trie.insert("Transfer Learning", kind="title", weight=2.0)
    trie.insert("transformer", kind="term", weight=1.0)
    results = trie.suggest("trans", limit=5)
    assert len(results) == 3
    assert results[0].text == "Transformer Architecture"


def test_fuzzy_trigram_and_damerau_levenshtein():
    assert damerau_levenshtein("transformer", "trnasformer") == 1
    matcher = FuzzyMatcher()
    for word, freq in [("transformer", 10), ("attention", 8), ("retrieval", 6)]:
        matcher.add_term(word, freq=freq)
    assert matcher.correct_query("trnasformer atention") == "transformer attention"


def test_ir_metrics():
    ranked = ["a", "b", "c", "d"]
    qrels = {"a": 3, "c": 2}
    assert ndcg_at_k(ranked, qrels, k=10) == pytest.approx(0.9558, rel=1e-3)
    assert mrr_at_k(ranked, {"b", "c"}, k=10) == pytest.approx(0.5)
    assert recall_at_k(ranked, {"a", "c", "z"}, k=4) == pytest.approx(2 / 3)
    assert precision_at_k(ranked, {"a", "c"}, k=4) == pytest.approx(0.5)


def test_seed_corpus_and_hybrid_search():
    docs = load_jsonl(SEED_PATH)
    assert len(docs) >= 60
    eng = SearchEngine(vector_backend="hashed", vector_dim=192)
    eng.index_documents(docs)

    res = eng.search("transformer self attention", mode="hybrid")
    assert res.hits[0].doc_id == "arxiv:1706.03762"
    assert res.hits[0].breakdown.bm25_score > 0
    assert res.hits[0].breakdown.vector_score > 0

    # IVF ANN path works on >=32 docs
    ann_res = eng.search("nearest neighbor graph", mode="vector", use_ann=True)
    assert ann_res.ann_mode == "ivf"
    assert any(h.doc_id == "arxiv:1603.09320" for h in ann_res.hits[:3])

    # Similar docs ("More Like This")
    similar = eng.find_similar("arxiv:2005.11401", top_k=5)
    assert similar
    assert all(h.doc_id != "arxiv:2005.11401" for h in similar)


def test_fastapi_endpoints(engine: SearchEngine, tmp_path: Path, monkeypatch):
    monkeypatch.setattr("api.main.INDEX_DIR", tmp_path / "idx")
    set_engine(engine)
    client = TestClient(app)

    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["active_docs"] == 4

    search = client.get("/api/search", params={"q": "attention", "mode": "hybrid"})
    assert search.status_code == 200
    body = search.json()
    assert body["hits"][0]["doc_id"] == "d1"

    suggest = client.get("/api/suggest", params={"q": "att"})
    assert suggest.status_code == 200
    assert len(suggest.json()) >= 1

    detail = client.get("/api/docs/d1")
    assert detail.status_code == 200
    assert detail.json()["document"]["doc_id"] == "d1"

    up = client.post(
        "/api/docs",
        json={
            "doc_id": "d_api",
            "title": "FastAPI Hybrid Search Gateway",
            "body": "Serving async semantic and lexical search with Pydantic validation.",
            "categories": ["cs.SE"],
            "year": 2025,
        },
    )
    assert up.status_code == 200
    assert up.json()["active_docs"] == 5

    deleted = client.delete("/api/docs/d_api")
    assert deleted.status_code == 200
    assert deleted.json()["tombstones"] == 1

    compacted = client.post("/api/index/compact")
    assert compacted.status_code == 200
    assert compacted.json()["tombstones_reclaimed"] == 1

    stats = client.get("/api/stats")
    assert stats.status_code == 200
    assert stats.json()["active_docs"] == 4

    chk = client.post("/api/index/checkpoint")
    assert chk.status_code == 200
    assert chk.json()["status"] == "checkpointed"


def test_bloom_filter_zero_false_negatives():
    bf = BloomFilter(expected_items=500, false_positive_rate=0.01)
    terms = [f"term_{i}" for i in range(500)]
    bf.add_all(terms)
    for t in terms:
        assert t in bf
    false_positives = sum(1 for i in range(500, 1000) if f"term_{i}" in bf)
    assert false_positives < 25  # Well within statistical bound for p=0.01


def test_vbyte_delta_compression_roundtrip():
    values = [3, 4, 10, 128, 129, 5000, 100000]
    encoded = encode_sorted_gaps(values)
    assert len(encoded) < len(values) * 4
    assert decode_sorted_gaps(encoded) == values

    docs = load_jsonl(SEED_PATH)
    eng = SearchEngine(vector_backend="hashed", vector_dim=128)
    eng.index_documents(docs)
    report = measure_postings_compression(eng.index.postings)
    assert report["compression_ratio"] > 2.0


def test_hnsw_graph_ann_high_recall():
    import numpy as np

    rng = np.random.default_rng(7)
    vecs = rng.normal(size=(120, 32)).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)

    hnsw = HNSWIndex(m=12, ef_construction=80, ef_search=64, seed=7)
    hnsw.build(list(range(120)), vecs)
    assert hnsw.size == 120
    assert hnsw.num_layers >= 1

    hits = hnsw.search(vecs[42], top_k=5)
    assert hits[0][0] == 42
    assert hits[0][1] == pytest.approx(1.0, abs=1e-4)

    # Soft delete hides vector immediately
    hnsw.remove(42)
    after = hnsw.search(vecs[42], top_k=5)
    assert all(doc_id != 42 for doc_id, _ in after)


def test_wal_crash_recovery_and_corrupted_tail(tmp_path: Path):
    wal_path = tmp_path / "test.wal"
    eng1 = SearchEngine(vector_backend="hashed", vector_dim=64, wal_path=wal_path)
    doc = Document(
        doc_id="wal:1",
        title="Write Ahead Log Recovery",
        body="CRC32 checksums protect append-only WAL durability against torn writes.",
        categories=["cs.DB"],
        year=2025,
    )
    eng1.add_document(doc)
    eng1.add_document(
        Document(doc_id="wal:2", title="Temp Doc", body="Should be deleted via WAL.", year=2025)
    )
    eng1.delete_document("wal:2")

    # Simulate torn/corrupted write at tail of WAL
    with wal_path.open("a", encoding="utf-8") as fh:
        fh.write('{"crc":12345,"payload":"corrupted"}\n')

    eng2 = SearchEngine(vector_backend="hashed", vector_dim=64, wal_path=wal_path)
    applied, corrupted = eng2.replay_wal()
    assert applied == 3
    assert corrupted == 1
    assert eng2.get_document("wal:1") is not None
    assert eng2.get_document("wal:2") is None


def test_lru_cache_hit_and_write_invalidation(engine: SearchEngine):
    r1 = engine.search("transformer attention", mode="adaptive", use_cache=True)
    assert r1.cache_hit is False
    r2 = engine.search("transformer attention", mode="adaptive", use_cache=True)
    assert r2.cache_hit is True
    assert r2.query_intent is not None

    # Mutation bumps index version and invalidates stale cached results
    engine.add_document(
        Document(doc_id="d_new", title="New Transformer", body="Fresh attention paper.", year=2026)
    )
    r3 = engine.search("transformer attention", mode="adaptive", use_cache=True)
    assert r3.cache_hit is False


def test_adaptive_router_prf_mmr_and_grounded_answer():
    docs = load_jsonl(SEED_PATH)
    eng = SearchEngine(vector_backend="hashed", vector_dim=192)
    eng.index_documents(docs)

    res = eng.search(
        "how to reduce LLM hallucinations with retrieval citations?",
        mode="adaptive",
        ann_mode="hnsw",
        mmr=True,
        expand=True,
        include_answer=True,
    )
    assert res.query_intent == "conceptual"
    assert res.ann_mode == "hnsw"
    assert res.mmr_applied is True
    assert len(res.expanded_terms) >= 1
    assert res.answer is not None
    assert "[1]" in res.answer["summary"]
    assert len(res.answer["citations"]) >= 1

    # Nonexistent token triggers Bloom filter negative skip
    miss = eng.search("zxqvbnmlkjh", mode="bm25", include_answer=False)
    assert miss.bloom_skips >= 1


def test_binary_vbyte_segment_mmap_roundtrip(tmp_path: Path):
    from strata.binary_postings import BinaryPostingsSegment

    docs = load_jsonl(SEED_PATH)
    eng = SearchEngine(vector_backend="hashed", vector_dim=128)
    eng.index_documents(docs)

    seg = eng.bm25.build_binary_segment(block_size=8)
    assert seg.total_blocks > 0
    size_bytes = seg.save(tmp_path / "seg")
    assert size_bytes > 0
    assert (tmp_path / "seg" / "postings.bin").exists()
    assert (tmp_path / "seg" / "postings_dir.json").exists()

    loaded = BinaryPostingsSegment.load(tmp_path / "seg", use_mmap=True)
    assert loaded is not None
    assert loaded.is_mmapped is True
    assert loaded.term_count == seg.term_count
    assert loaded.total_blocks == seg.total_blocks

    # Verify a real block decodes identically
    sample_term = next(iter(loaded._blocks.keys()))
    orig_ids, orig_wtfs = seg.decode_block(seg.get_blocks(sample_term)[0])
    load_ids, load_wtfs = loaded.decode_block(loaded.get_blocks(sample_term)[0])
    assert load_ids == orig_ids
    assert load_wtfs == pytest.approx(orig_wtfs, rel=1e-5)
    loaded.close()


def test_block_max_wand_matches_exhaustive_bm25f():
    import random

    rng = random.Random(123)
    vocab = [
        "search", "engine", "inverted", "index", "vector", "hnsw", "graph",
        "bm25", "ranking", "compression", "vbyte", "delta", "block", "wand",
        "cache", "bloom", "filter", "wal", "segment", "compaction",
    ]
    docs = [
        Document(
            doc_id=f"d{i}",
            title=" ".join(rng.sample(vocab, 4)),
            body=" ".join(rng.choices(vocab, k=20)),
            categories=["cs.IR"],
            year=2025,
        )
        for i in range(260)
    ]
    eng = SearchEngine(vector_backend="hashed", vector_dim=64)
    eng.index_documents(docs)
    # Small block size exercises multi-block skipping and pruning
    eng.bm25.build_binary_segment(block_size=8)

    test_queries = ["search engine index", "hnsw vector graph", "compression vbyte block wand"]
    total_skipped = 0
    total_docs_skipped = 0
    for q in test_queries:
        exhaustive = eng.search(
            q, mode="bm25", page_size=10, candidate_depth=10,
            use_wand=False, use_cache=False, include_answer=False,
        )
        bmw = eng.search(
            q, mode="bm25", page_size=10, candidate_depth=10,
            use_wand=True, use_cache=False, include_answer=False,
        )
        assert bmw.wand["used_wand"] is True
        total_skipped += bmw.wand["blocks_skipped"]
        total_docs_skipped += bmw.wand["docs_skipped"]

        # Scores match exhaustive BM25F identically (cutoff slot may differ on exact score ties)
        assert [round(h.score, 4) for h in bmw.hits] == [
            round(h.score, 4) for h in exhaustive.hits
        ]
    assert total_docs_skipped > 0
    assert total_skipped >= 0


def test_sq8_scalar_quantization_accuracy_and_compression():
    import numpy as np
    from strata.quantization import ScalarQuantizerSQ8

    rng = np.random.default_rng(11)
    mat = rng.normal(size=(500, 128)).astype(np.float32)
    mat /= np.linalg.norm(mat, axis=1, keepdims=True)

    sq8 = ScalarQuantizerSQ8()
    sq8.fit_encode(mat)
    st = sq8.stats()
    assert st["compression_ratio"] >= 3.8
    assert st["ram_saved_pct"] >= 73.0
    assert st["reconstruction_cosine"] >= 0.995

    sims = sq8.asymmetric_dot(mat[17])
    assert int(np.argmax(sims)) == 17

    # Integration with SearchEngine
    docs = load_jsonl(SEED_PATH)
    eng = SearchEngine(vector_backend="hashed", vector_dim=128)
    eng.index_documents(docs)
    res_fp32 = eng.search("transformer attention", mode="vector", ann_mode="exact", quant_mode="fp32", use_cache=False, include_answer=False)
    res_sq8 = eng.search("transformer attention", mode="vector", ann_mode="exact", quant_mode="sq8", use_cache=False, include_answer=False)
    assert res_sq8.quant_mode == "sq8"
    assert res_sq8.hits[0].doc_id == res_fp32.hits[0].doc_id


def test_api_tier1_params_and_telemetry(engine: SearchEngine):
    set_engine(engine)
    client = TestClient(app)

    r = client.get("/api/search", params={"q": "attention", "mode": "adaptive", "quant": "sq8", "wand": "true"})
    assert r.status_code == 200
    body = r.json()
    assert body["quant_mode"] == "sq8"
    assert body["wand"]["used_wand"] is True

    st = client.get("/api/stats").json()
    assert st["binary_segment"]["enabled"] is True
    assert st["quantization"]["enabled"] is True


def test_beir_loader_roundtrip(tmp_path: Path):
    import json
    from eval.beir_loader import load_beir_dataset

    bdir = tmp_path / "scifact"
    (bdir / "qrels").mkdir(parents=True)
    (bdir / "corpus.jsonl").write_text(
        json.dumps({"_id": "c1", "title": "Paper 1", "text": "About transformers."}) + "\n"
        + json.dumps({"_id": "c2", "title": "Paper 2", "text": "About databases."}) + "\n",
        encoding="utf-8",
    )
    (bdir / "queries.jsonl").write_text(
        json.dumps({"_id": "q1", "text": "transformers"}) + "\n",
        encoding="utf-8",
    )
    (bdir / "qrels" / "test.tsv").write_text(
        "query-id\tcorpus-id\tscore\nq1\tc1\t1\n",
        encoding="utf-8",
    )

    docs, queries = load_beir_dataset(bdir, split="test")
    assert len(docs) == 2
    assert len(queries) == 1
    assert queries[0]["qrels"] == {"c1": 1}




def test_answer_abstains_when_no_sentence_matches(engine: SearchEngine):
    from strata.answer import NOT_ENOUGH_INFO, synthesize_answer

    docs = [engine.get_document("d1")]
    ans = synthesize_answer("recipe for chocolate cake", docs, engine.analyzer)
    assert ans.abstained and ans.summary == NOT_ENOUGH_INFO and not ans.citations

    on_topic = synthesize_answer("self-attention replaces recurrence", docs, engine.analyzer)
    assert not on_topic.abstained and on_topic.citations


def test_answer_trusts_strong_semantic_support(engine: SearchEngine):
    from strata.answer import synthesize_answer

    docs = [engine.get_document("d1")]
    # One of five query terms appears in the document: weak term overlap.
    q = "parallel stacking deep wide nets"
    weak = synthesize_answer(q, docs, engine.analyzer, semantic_support=0.3, min_semantic_support=0.58)
    strong = synthesize_answer(q, docs, engine.analyzer, semantic_support=0.8, min_semantic_support=0.58)
    assert weak.abstained
    assert not strong.abstained and strong.citations


def test_typo_query_searches_corrected_spelling(engine: SearchEngine):
    resp = engine.search("atention transformrs", mode="bm25", use_cache=False)
    assert resp.corrected_query is not None
    assert resp.hits, "should return hits for the corrected query"
    assert resp.query == "atention transformrs"


def test_real_words_are_not_auto_corrected(engine: SearchEngine):
    assert engine.fuzzy.correct_query("atention transformrs", strict=True) is not None
    resp = engine.search("recipe for chocolate cake", mode="bm25", use_cache=False)
    assert resp.corrected_query is None


def test_write_endpoints_respect_read_only_and_admin_token(engine: SearchEngine, monkeypatch):
    from fastapi.testclient import TestClient

    import api.main as api_main

    api_main.set_engine(engine)
    client = TestClient(api_main.app)
    doc = {"doc_id": "ro-1", "title": "Read only test", "body": "Body text for the read only test."}

    monkeypatch.setenv("STRATA_READ_ONLY", "1")
    monkeypatch.delenv("STRATA_ADMIN_TOKEN", raising=False)
    assert client.post("/api/docs", json=doc).status_code == 403
    assert client.delete("/api/docs/d1").status_code == 403
    assert client.get("/api/health").json()["read_only"] is True
    assert client.get("/api/search", params={"q": "attention"}).status_code == 200

    monkeypatch.setenv("STRATA_ADMIN_TOKEN", "s3cret")
    assert client.post("/api/docs", json=doc).status_code == 401
    assert client.post("/api/docs", json=doc, headers={"X-Admin-Token": "wrong"}).status_code == 401
    assert client.post("/api/docs", json=doc, headers={"X-Admin-Token": "s3cret"}).status_code == 200
