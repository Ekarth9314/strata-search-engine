"""INT8 / UINT8 Scalar Vector Quantization (SQ8) built from scratch in NumPy.

Compresses float32 embeddings ~4× in RAM using per-dimension affine quantization:
    ``q[d] = clip(round((x[d] - min[d]) / scale[d]), 0, 255)``

Scores queries via **asymmetric dot product** (query stays float32, corpus stays
1-byte-per-dim uint8):
    ``dot(query, x_hat) = codes @ (query * scale) + dot(query, mins)``

This mirrors the SQ8 compression used in Faiss (`IndexScalarQuantizer`), Qdrant,
and Apache Lucene (`ScalarQuantizedVectors`).
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np


class ScalarQuantizerSQ8:
    """Per-dimension asymmetric 8-bit scalar quantizer (SQ8)."""

    def __init__(self) -> None:
        self.dim: int = 0
        self.mins: np.ndarray = np.zeros((0,), dtype=np.float32)
        self.scales: np.ndarray = np.zeros((0,), dtype=np.float32)
        self.inv_scales: np.ndarray = np.zeros((0,), dtype=np.float32)
        self.codes: np.ndarray = np.zeros((0, 0), dtype=np.uint8)
        self._fp32_bytes: int = 0
        self._mean_abs_err: float = 0.0
        self._mean_cos_sim: float = 1.0

    @property
    def is_fitted(self) -> bool:
        return self.codes.shape[0] > 0 and self.dim > 0

    @property
    def memory_bytes(self) -> int:
        return int(self.codes.nbytes + self.mins.nbytes + self.scales.nbytes)

    def fit_encode(self, matrix: np.ndarray) -> np.ndarray:
        """Calibrate per-dimension ranges and quantize an ``(N, D)`` float32 matrix."""
        mat = np.asarray(matrix, dtype=np.float32)
        if mat.ndim != 2 or mat.shape[0] == 0:
            self.dim = int(mat.shape[1]) if mat.ndim == 2 else 0
            self.codes = np.zeros((0, self.dim), dtype=np.uint8)
            self._fp32_bytes = 0
            self._mean_abs_err = 0.0
            self._mean_cos_sim = 1.0
            return self.codes

        n, d = mat.shape
        self.dim = int(d)
        self._fp32_bytes = int(mat.nbytes)

        mins = mat.min(axis=0).astype(np.float32)
        maxs = mat.max(axis=0).astype(np.float32)
        spans = maxs - mins
        # Avoid divide-by-zero on constant dimensions
        safe_spans = np.where(spans > 1e-12, spans, 1.0).astype(np.float32)
        scales = (safe_spans / 255.0).astype(np.float32)
        inv_scales = np.where(spans > 1e-12, 255.0 / safe_spans, 0.0).astype(np.float32)

        self.mins = mins
        self.scales = scales
        self.inv_scales = inv_scales
        self.codes = self.encode(mat)

        # Measure reconstruction fidelity on up to 256 sample vectors
        sample_n = min(n, 256)
        sample_orig = mat[:sample_n]
        sample_recon = self.decode(self.codes[:sample_n])
        self._mean_abs_err = float(np.mean(np.abs(sample_orig - sample_recon)))
        recon_norms = np.linalg.norm(sample_recon, axis=1)
        orig_norms = np.linalg.norm(sample_orig, axis=1)
        denom = np.where(recon_norms * orig_norms > 1e-12, recon_norms * orig_norms, 1.0)
        self._mean_cos_sim = float(np.mean(np.sum(sample_orig * sample_recon, axis=1) / denom))
        return self.codes

    def encode(self, vectors: np.ndarray) -> np.ndarray:
        """Quantize float32 vector(s) using calibrated ranges."""
        arr = np.asarray(vectors, dtype=np.float32)
        q = np.rint((arr - self.mins) * self.inv_scales)
        return np.clip(q, 0.0, 255.0).astype(np.uint8)

    def decode(self, codes: np.ndarray) -> np.ndarray:
        """Reconstruct approximate float32 vector(s) from uint8 codes."""
        return codes.astype(np.float32) * self.scales + self.mins

    def append(self, vector: np.ndarray) -> None:
        """Incrementally quantize and append one vector using existing calibration."""
        if not self.is_fitted:
            self.fit_encode(np.asarray(vector, dtype=np.float32).reshape(1, -1))
            return
        vec = np.asarray(vector, dtype=np.float32).reshape(1, -1)
        if vec.shape[1] != self.dim:
            return
        code = self.encode(vec)
        self.codes = np.vstack([self.codes, code])
        self._fp32_bytes += int(vec.nbytes)

    def asymmetric_dot(
        self,
        query: np.ndarray,
        row_indices: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Compute approximate cosine similarities via asymmetric FP32×UINT8 dot product."""
        if not self.is_fitted:
            return np.zeros((0,), dtype=np.float32)
        q = np.asarray(query, dtype=np.float32)
        q_scaled = q * self.scales
        q_offset = float(np.dot(q, self.mins))
        target = self.codes if row_indices is None else self.codes[row_indices]
        return (target.astype(np.float32) @ q_scaled) + q_offset

    def stats(self) -> Dict[str, float | int | bool]:
        mem = self.memory_bytes
        ratio = (self._fp32_bytes / mem) if mem > 0 else 1.0
        saved_pct = ((1.0 - mem / self._fp32_bytes) * 100.0) if self._fp32_bytes > 0 else 0.0
        return {
            "enabled": self.is_fitted,
            "dtype": "uint8",
            "vectors": int(self.codes.shape[0]),
            "dim": self.dim,
            "fp32_bytes": self._fp32_bytes,
            "sq8_bytes": mem,
            "compression_ratio": round(ratio, 2),
            "ram_saved_pct": round(saved_pct, 1),
            "mean_abs_error": round(self._mean_abs_err, 6),
            "reconstruction_cosine": round(self._mean_cos_sim, 5),
        }
