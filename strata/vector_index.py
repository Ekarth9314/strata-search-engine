"""Dense semantic vector store with Exact Cosine & from-scratch IVF ANN.

Embedding backends (auto-selected in priority order):
1. ``sentence-transformers`` (default ``BAAI/bge-small-en-v1.5``, override with
   ``STRATA_EMBED_MODEL``) if installed. Runs on the GPU when one is available.
2. ``lsa`` (TF-IDF + TruncatedSVD via scikit-learn) — no model download, fast
   enough for CI, but much weaker than a neural model on paraphrased queries.
3. ``hashed`` (pure-NumPy signed random projection over word + char n-grams) —
   zero extra ML dependencies fallback.

Supports:
- Incremental vector insertion / deletion (masking tombstoned rows).
- **Exact cosine similarity** via L2-normalized matrix-vector dot product.
- **IVF (Inverted File Index)** approximate nearest neighbors using k-means
  centroids built from scratch in NumPy (configurable ``nlist`` and ``nprobe``).
- ``find_similar(doc_id, top_k)`` for "More Like This" recommendations.
"""

from __future__ import annotations

import os

import hashlib
import math
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from strata.hnsw import HNSWIndex
from strata.models import Document
from strata.quantization import ScalarQuantizerSQ8


def _l2_normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=-1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return (matrix / norms).astype(np.float32, copy=False)


class _HashedEmbedder:
    """Deterministic pure-NumPy random-projection embedder (word + char n-grams)."""

    name = "hashed-ngram"

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim

    def _encode_one(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        lowered = text.lower()
        tokens = lowered.split()
        features: List[Tuple[str, float]] = []
        for tok in tokens:
            clean = tok.strip(".,;:!?()[]{}'\"")
            if len(clean) >= 2:
                features.append((f"w:{clean}", 1.5))
                if len(clean) >= 4:
                    padded = f"<{clean}>"
                    for i in range(len(padded) - 2):
                        features.append((f"c:{padded[i:i+3]}", 0.35))
        for feat, weight in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            val = int.from_bytes(digest, "little")
            bucket = val % self.dim
            sign = 1.0 if ((val >> 32) & 1) else -1.0
            vec[bucket] += sign * weight
        return vec

    def fit_transform(self, texts: List[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        mat = np.vstack([self._encode_one(t) for t in texts])
        return _l2_normalize(mat)

    def transform(self, texts: List[str]) -> np.ndarray:
        return self.fit_transform(texts)


class _LSAEmbedder:
    """TF-IDF + TruncatedSVD (Latent Semantic Analysis) dense embedder."""

    name = "lsa-tfidf-svd"

    def __init__(self, dim: int = 192) -> None:
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.target_dim = dim
        self.dim = dim
        self._vectorizer = TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 2),
            sublinear_tf=True,
            max_features=25000,
        )
        self._svd: Optional[TruncatedSVD] = None

    def fit_transform(self, texts: List[str]) -> np.ndarray:
        from sklearn.decomposition import TruncatedSVD

        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        tfidf = self._vectorizer.fit_transform(texts)
        max_components = min(self.target_dim, tfidf.shape[0] - 1, tfidf.shape[1] - 1)
        if max_components < 2:
            dense = tfidf.toarray().astype(np.float32)
            self.dim = dense.shape[1]
            return _l2_normalize(dense)
        self._svd = TruncatedSVD(n_components=max_components, random_state=42)
        reduced = self._svd.fit_transform(tfidf).astype(np.float32)
        self.dim = reduced.shape[1]
        return _l2_normalize(reduced)

    def transform(self, texts: List[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        tfidf = self._vectorizer.transform(texts)
        if self._svd is None:
            return _l2_normalize(tfidf.toarray().astype(np.float32))
        reduced = self._svd.transform(tfidf).astype(np.float32)
        return _l2_normalize(reduced)


DEFAULT_ST_MODEL = os.environ.get("STRATA_EMBED_MODEL", "BAAI/bge-small-en-v1.5")

# Retrieval models trained with an instruction on the query side only.
_QUERY_PREFIXES = {
    "bge": "Represent this sentence for searching relevant passages: ",
    "e5": "query: ",
}
_DOC_PREFIXES = {"e5": "passage: "}


def _prefix_for(model_name: str, table: Dict[str, str]) -> str:
    low = model_name.lower()
    for key, prefix in table.items():
        if key in low:
            return prefix
    return ""


class _SentenceTransformerEmbedder:
    """Neural dense embedder powered by sentence-transformers."""

    def __init__(self, model_name: str = DEFAULT_ST_MODEL) -> None:
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.name = f"st:{model_name}"
        self._model = SentenceTransformer(model_name)
        self.dim = int(self._model.get_sentence_embedding_dimension())
        self._query_prefix = _prefix_for(model_name, _QUERY_PREFIXES)
        # Cosine cut-off for the answer box. 0.58 for bge-small comes from
        # eval/calibrate_answer.py: off-topic queries peaked at 0.545, labelled
        # on-topic queries started at 0.743, and casually worded on-topic
        # questions scored about 0.59. Other models need their own calibration.
        default_support = "0.58" if "bge-small" in model_name.lower() else ""
        raw_support = os.environ.get("STRATA_MIN_ANSWER_SUPPORT", default_support)
        self.min_answer_support: Optional[float] = float(raw_support) if raw_support else None
        self._doc_prefix = _prefix_for(model_name, _DOC_PREFIXES)

    def fit_transform(self, texts: List[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return self._encode([self._doc_prefix + t for t in texts])

    def transform(self, texts: List[str]) -> np.ndarray:
        return self.fit_transform(texts)

    def transform_query(self, texts: List[str]) -> np.ndarray:
        return self._encode([self._query_prefix + t for t in texts])

    def _encode(self, texts: List[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        embs = self._model.encode(
            texts,
            batch_size=64,
            show_progress_bar=False,
            normalize_embeddings=True,
        )
        return np.asarray(embs, dtype=np.float32)


def build_embedder(preference: str = "auto", dim: int = 192):
    """Select the strongest available embedding backend."""
    if preference == "sentence-transformers":
        return _SentenceTransformerEmbedder()
    if preference == "lsa":
        return _LSAEmbedder(dim=dim)
    if preference == "hashed":
        return _HashedEmbedder(dim=dim)

    # Auto mode: prefer sentence-transformers if installed AND cached/requested,
    # otherwise cleanly use LSA (scikit-learn), then pure-NumPy hashed projections.
    try:
        import sentence_transformers  # noqa: F401

        return _SentenceTransformerEmbedder()
    except Exception:
        pass
    try:
        import sklearn  # noqa: F401

        return _LSAEmbedder(dim=dim)
    except Exception:
        return _HashedEmbedder(dim=dim)


def _doc_to_text(doc: Document) -> str:
    tags = " ".join(doc.tags)
    cats = " ".join(doc.categories)
    return f"{doc.title}. {doc.title}. {doc.body} {tags} {cats}".strip()


class VectorIndex:
    """Dense vector index supporting Exact Cosine & from-scratch IVF ANN."""

    def __init__(
        self,
        backend: str = "auto",
        dim: int = 192,
        nlist: int = 16,
        nprobe: int = 4,
    ) -> None:
        self._preference = backend
        self._target_dim = dim
        self.embedder = build_embedder(backend, dim=dim)
        self.dim: int = getattr(self.embedder, "dim", dim)
        self.nlist = nlist
        self.nprobe = nprobe

        # Matrix of L2-normalized vectors aligned by row index
        self.matrix: np.ndarray = np.zeros((0, self.dim), dtype=np.float32)
        self._internal_ids: List[int] = []
        self._id_to_row: Dict[int, int] = {}
        self._active_mask: np.ndarray = np.zeros((0,), dtype=bool)

        # IVF (Inverted File Index) k-means structures built from scratch
        self._centroids: Optional[np.ndarray] = None
        self._ivf_lists: Dict[int, np.ndarray] = {}

        # HNSW (Hierarchical Navigable Small World) graph ANN built from scratch
        self.hnsw = HNSWIndex(m=16, ef_construction=100, ef_search=64)

        # SQ8 (UINT8) Scalar Vector Quantizer for ~4x RAM compression
        self.sq8 = ScalarQuantizerSQ8()

    @property
    def backend_name(self) -> str:
        return getattr(self.embedder, "name", "unknown")

    @property
    def min_answer_support(self) -> Optional[float]:
        """Cosine above which retrieval counts as on-topic, for calibrated models only."""
        return getattr(self.embedder, "min_answer_support", None)

    @property
    def has_ivf(self) -> bool:
        return self._centroids is not None and len(self._ivf_lists) > 0

    @property
    def has_hnsw(self) -> bool:
        return self.hnsw.size > 0

    def get_vector(self, internal_id: int) -> Optional[np.ndarray]:
        """Return the unit-normalized embedding vector for an active document."""
        row = self._id_to_row.get(internal_id)
        if row is None or not self._active_mask[row]:
            return None
        return self.matrix[row]

    def fit_documents(self, items: List[Tuple[int, Document]]) -> None:
        """Fit embedder and build dense matrix + IVF index over all documents."""
        if not items:
            self.matrix = np.zeros((0, self.dim), dtype=np.float32)
            self._internal_ids = []
            self._id_to_row = {}
            self._active_mask = np.zeros((0,), dtype=bool)
            self._centroids = None
            self._ivf_lists = {}
            return

        ids = [doc_id for doc_id, _ in items]
        texts = [_doc_to_text(doc) for _, doc in items]
        mat = self.embedder.fit_transform(texts)
        self.dim = int(mat.shape[1])
        self.matrix = mat
        self._internal_ids = ids
        self._id_to_row = {doc_id: row for row, doc_id in enumerate(ids)}
        self._active_mask = np.ones((len(ids),), dtype=bool)
        self._build_ivf()
        self.hnsw.build(ids, mat)
        self.sq8.fit_encode(mat)

    def add_document(self, internal_id: int, doc: Document) -> None:
        """Incrementally embed and append a single document vector."""
        text = _doc_to_text(doc)
        if self.matrix.shape[0] == 0:
            self.fit_documents([(internal_id, doc)])
            return
        vec = self.embedder.transform([text])
        if vec.shape[1] != self.matrix.shape[1]:
            # Dimension mismatch (e.g., fitted on tiny corpus) — skip safely
            return
        row = self.matrix.shape[0]
        self.matrix = np.vstack([self.matrix, vec])
        self._internal_ids.append(internal_id)
        self._id_to_row[internal_id] = row
        self._active_mask = np.append(self._active_mask, True)

        # Assign new row into nearest IVF centroid bucket if IVF is built
        if self._centroids is not None and self._centroids.shape[0] > 0:
            sims = self._centroids @ vec[0]
            cid = int(np.argmax(sims))
            existing = self._ivf_lists.get(cid)
            if existing is None or existing.size == 0:
                self._ivf_lists[cid] = np.array([row], dtype=np.int32)
            else:
                self._ivf_lists[cid] = np.append(existing, np.int32(row))

        # Incrementally wire into HNSW graph & SQ8 quantizer
        self.hnsw.add(internal_id, vec[0])
        self.sq8.append(vec[0])

    def remove_document(self, internal_id: int) -> None:
        """Mask a deleted document out of vector, IVF, and HNSW search results."""
        row = self._id_to_row.pop(internal_id, None)
        if row is not None and row < self._active_mask.shape[0]:
            self._active_mask[row] = False
        self.hnsw.remove(internal_id)

    def _build_ivf(self, max_iter: int = 12) -> None:
        """Build an Inverted File Index (k-means Voronoi cells) from scratch."""
        n = self.matrix.shape[0]
        if n < 32:
            self._centroids = None
            self._ivf_lists = {}
            return

        k = min(max(4, int(math.sqrt(n))), self.nlist, n)
        rng = np.random.default_rng(42)
        init_idx = rng.choice(n, size=k, replace=False)
        centroids = self.matrix[init_idx].copy()

        assignments = np.zeros(n, dtype=np.int32)
        for _ in range(max_iter):
            # Cosine similarity since vectors are unit-normalized
            sims = self.matrix @ centroids.T
            new_assignments = np.argmax(sims, axis=1).astype(np.int32)
            if np.array_equal(new_assignments, assignments):
                break
            assignments = new_assignments
            for c in range(k):
                mask = assignments == c
                if np.any(mask):
                    centroids[c] = self.matrix[mask].mean(axis=0)
            centroids = _l2_normalize(centroids)

        self._centroids = centroids
        self._ivf_lists = {}
        for c in range(k):
            rows = np.where(assignments == c)[0].astype(np.int32)
            if rows.size > 0:
                self._ivf_lists[c] = rows

    def search(
        self,
        query: str,
        top_k: int = 50,
        allowed_doc_ids: Optional[Set[int]] = None,
        use_ann: bool = False,
        ann_mode: str = "exact",
        quant_mode: str = "fp32",
        nprobe: Optional[int] = None,
        ef_search: Optional[int] = None,
    ) -> List[Tuple[int, float]]:
        """Return top-K ``(internal_doc_id, cosine_similarity)`` pairs."""
        if not query.strip() or self.matrix.shape[0] == 0:
            return []
        q_vec = self._embed_query(query)
        if q_vec.shape[1] != self.matrix.shape[1]:
            return []
        effective_mode = ann_mode if ann_mode in {"exact", "ivf", "hnsw"} else "exact"
        if use_ann and effective_mode == "exact":
            effective_mode = "ivf"
        if effective_mode == "hnsw" and self.has_hnsw:
            return self.hnsw.search(
                q_vec[0],
                top_k=top_k,
                ef=ef_search,
                allowed_doc_ids=allowed_doc_ids,
            )
        return self._score_vector(
            q_vec[0],
            top_k=top_k,
            allowed_doc_ids=allowed_doc_ids,
            use_ann=(effective_mode == "ivf"),
            use_sq8=(quant_mode == "sq8" and self.sq8.is_fitted),
            nprobe=nprobe,
        )

    def sentence_similarity(self, query: str, sentences: List[str]) -> List[float]:
        """Cosine between the query and each sentence, using the same embedder."""
        if not sentences:
            return []
        q = self._embed_query(query)[0]
        mat = self.embedder.transform(sentences)
        return [float(x) for x in mat @ q]

    def _embed_query(self, query: str) -> np.ndarray:
        encode = getattr(self.embedder, "transform_query", None) or self.embedder.transform
        return encode([query])

    def find_similar(
        self,
        internal_id: int,
        top_k: int = 6,
    ) -> List[Tuple[int, float]]:
        """Find the nearest neighbors to an existing document ('More Like This')."""
        row = self._id_to_row.get(internal_id)
        if row is None or not self._active_mask[row]:
            return []
        results = self._score_vector(
            self.matrix[row],
            top_k=top_k + 1,
            allowed_doc_ids=None,
            use_ann=False,
        )
        return [(did, score) for did, score in results if did != internal_id][:top_k]

    def _score_vector(
        self,
        q: np.ndarray,
        top_k: int,
        allowed_doc_ids: Optional[Set[int]],
        use_ann: bool,
        use_sq8: bool = False,
        nprobe: Optional[int] = None,
    ) -> List[Tuple[int, float]]:
        if use_ann and self.has_ivf and self._centroids is not None:
            probes = min(nprobe or self.nprobe, self._centroids.shape[0])
            c_sims = self._centroids @ q
            top_cells = np.argpartition(c_sims, -probes)[-probes:]
            candidate_rows = np.concatenate(
                [self._ivf_lists[int(c)] for c in top_cells if int(c) in self._ivf_lists]
            )
            if candidate_rows.size == 0:
                return []
            candidate_rows = candidate_rows[self._active_mask[candidate_rows]]
            if allowed_doc_ids is not None:
                candidate_rows = np.array(
                    [r for r in candidate_rows if self._internal_ids[int(r)] in allowed_doc_ids],
                    dtype=np.int32,
                )
            if candidate_rows.size == 0:
                return []
            if use_sq8 and self.sq8.is_fitted:
                sims = self.sq8.asymmetric_dot(q, row_indices=candidate_rows)
            else:
                sims = self.matrix[candidate_rows] @ q
            k = min(top_k, sims.size)
            top_local = np.argpartition(sims, -k)[-k:]
            top_local = top_local[np.argsort(sims[top_local])[::-1]]
            return [
                (self._internal_ids[int(candidate_rows[i])], float(sims[i]))
                for i in top_local
                if sims[i] > 0.0
            ]

        # Exact vectorized cosine similarity (FP32 or asymmetric SQ8 INT8)
        if use_sq8 and self.sq8.is_fitted:
            sims = self.sq8.asymmetric_dot(q)
        else:
            sims = self.matrix @ q
        sims = np.where(self._active_mask, sims, -1.0)
        if allowed_doc_ids is not None:
            mask = np.zeros_like(self._active_mask)
            for did in allowed_doc_ids:
                r = self._id_to_row.get(did)
                if r is not None:
                    mask[r] = True
            sims = np.where(mask, sims, -1.0)

        positive_count = int(np.sum(sims > 0.0))
        if positive_count == 0:
            return []
        k = min(top_k, positive_count)
        top_rows = np.argpartition(sims, -k)[-k:]
        top_rows = top_rows[np.argsort(sims[top_rows])[::-1]]
        return [(self._internal_ids[int(r)], float(sims[r])) for r in top_rows]

    def save(self, directory: Path) -> int:
        """Persist embeddings matrix, SQ8 quantized codes & metadata."""
        directory.mkdir(parents=True, exist_ok=True)
        vec_path = directory / "vectors.npz"
        save_kwargs = {
            "matrix": self.matrix,
            "internal_ids": np.asarray(self._internal_ids, dtype=np.int32),
            "active_mask": self._active_mask,
        }
        if self.sq8.is_fitted:
            save_kwargs["sq8_codes"] = self.sq8.codes
            save_kwargs["sq8_mins"] = self.sq8.mins
            save_kwargs["sq8_scales"] = self.sq8.scales
        np.savez_compressed(vec_path, **save_kwargs)
        return vec_path.stat().st_size
