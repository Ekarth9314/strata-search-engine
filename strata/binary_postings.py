"""Binary Delta+VByte posting segment with block skip pointers & mmap decoding.

Unlike JSON posting maps, this module writes an actual compressed binary segment
(``postings.bin``) accompanied by a compact block directory (``postings_dir.json``):

Layout per term (blocks of up to ``block_size`` active documents, sorted by doc_id):
- Block metadata in directory:
    ``[offset, doc_bytes_len, doc_count, max_doc_id, max_wtf]``
- Binary payload in ``postings.bin``:
    - ``doc_ids``: Delta (gap) + Variable-Byte (VByte) encoded sorted internal doc IDs
    - ``wtf_vals``: Little-endian ``float32`` BM25F weighted pseudo-term frequencies
      (exact match to exhaustive BM25F, enabling zero-error Block-Max WAND pruning)

Supports memory-mapped (``mmap``) random-access block decoding so queries only
decompress the blocks they actually visit.
"""

from __future__ import annotations

import json
import mmap
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from strata.compression import decode_sorted_gaps, encode_sorted_gaps
from strata.inverted_index import FIELDS, InvertedIndex

MAGIC = b"STRATAV1"
DEFAULT_BLOCK_SIZE = 64


@dataclass(frozen=True)
class BlockMeta:
    """Compact skip pointer + exact Block-Max upper bound for one posting block."""

    offset: int
    doc_bytes_len: int
    doc_count: int
    max_doc_id: int
    max_wtf: float


@dataclass
class DecodeStats:
    """Per-query telemetry from real binary block decoding."""

    blocks_decoded: int = 0
    postings_decoded: int = 0
    bytes_decoded: int = 0


def _compute_term_wtf_map(
    index: InvertedIndex,
    term: str,
    field_weights: Dict[str, float],
    field_b: Dict[str, float],
    avg_lens: Dict[str, float],
) -> List[Tuple[int, float]]:
    """Aggregate BM25F weighted pseudo-tf for active docs containing ``term``."""
    acc: Dict[int, float] = {}
    for field in FIELDS:
        posting_map = index.postings[field].get(term)
        if not posting_map:
            continue
        weight = field_weights[field]
        b = field_b[field]
        avg_dl = avg_lens[field]
        doc_lens = index.doc_lengths[field]
        for doc_id, positions in posting_map.items():
            if not index.is_active(doc_id):
                continue
            tf = len(positions)
            dl = doc_lens.get(doc_id, 0)
            norm = 1.0 - b + b * (dl / avg_dl)
            acc[doc_id] = acc.get(doc_id, 0.0) + weight * (tf / max(norm, 1e-6))

    if not acc:
        return []
    return sorted(acc.items(), key=lambda kv: kv[0])


class BinaryPostingsSegment:
    """Compressed Delta+VByte binary postings store with block skip pointers."""

    def __init__(
        self,
        block_size: int = DEFAULT_BLOCK_SIZE,
        data: bytes = b"",
        blocks_by_term: Optional[Dict[str, List[BlockMeta]]] = None,
        term_max_wtf: Optional[Dict[str, float]] = None,
        bin_path: Optional[Path] = None,
        mmap_obj: Optional[mmap.mmap] = None,
        file_handle=None,
    ) -> None:
        self.block_size = block_size
        self._data = data
        self._blocks: Dict[str, List[BlockMeta]] = blocks_by_term or {}
        self._term_max_wtf: Dict[str, float] = term_max_wtf or {}
        self._bin_path = bin_path
        self._mmap = mmap_obj
        self._fh = file_handle

        # Stats
        self._raw_int32_bytes = 0
        self._compressed_doc_bytes = 0
        self._wtf_bytes = 0
        self._total_blocks = sum(len(v) for v in self._blocks.values())
        self._total_postings = sum(b.doc_count for v in self._blocks.values() for b in v)

    @property
    def term_count(self) -> int:
        return len(self._blocks)

    @property
    def total_blocks(self) -> int:
        return self._total_blocks

    @property
    def total_postings(self) -> int:
        return self._total_postings

    @property
    def is_mmapped(self) -> bool:
        return self._mmap is not None

    @property
    def total_bytes(self) -> int:
        if self._mmap is not None:
            return len(self._mmap)
        return len(self._data)

    def get_blocks(self, term: str) -> List[BlockMeta]:
        return self._blocks.get(term, [])

    def get_term_max_wtf(self, term: str) -> float:
        return self._term_max_wtf.get(term, 0.0)

    def decode_block(
        self,
        meta: BlockMeta,
        stats: Optional[DecodeStats] = None,
    ) -> Tuple[List[int], List[float]]:
        """Decode one compressed binary block (doc_ids + exact BM25F pseudo-tfs)."""
        buf = self._mmap if self._mmap is not None else self._data
        doc_start = meta.offset
        doc_end = doc_start + meta.doc_bytes_len
        wtf_end = doc_end + meta.doc_count * 4

        doc_ids = decode_sorted_gaps(bytes(buf[doc_start:doc_end]))
        wtf_vals = list(struct.unpack(f"<{meta.doc_count}f", buf[doc_end:wtf_end]))

        if stats is not None:
            stats.blocks_decoded += 1
            stats.postings_decoded += meta.doc_count
            stats.bytes_decoded += meta.doc_bytes_len + meta.doc_count * 4

        return doc_ids, wtf_vals

    def close(self) -> None:
        if self._mmap is not None:
            self._mmap.close()
            self._mmap = None
        if self._fh is not None:
            self._fh.close()
            self._fh = None

    def __del__(self) -> None:
        self.close()

    @classmethod
    def build_from_index(
        cls,
        index: InvertedIndex,
        field_weights: Dict[str, float],
        field_b: Dict[str, float],
        block_size: int = DEFAULT_BLOCK_SIZE,
    ) -> "BinaryPostingsSegment":
        """Compile an active :class:`InvertedIndex` into a binary VByte segment."""
        buf = bytearray(MAGIC)
        buf.extend(struct.pack("<II", 1, block_size))

        avg_lens = {f: max(index.avg_doc_length(f), 1.0) for f in FIELDS}
        all_terms = sorted(index.doc_freq.keys())

        blocks_by_term: Dict[str, List[BlockMeta]] = {}
        term_max_wtf: Dict[str, float] = {}
        raw_int32 = 0
        comp_doc_bytes = 0
        wtf_bytes = 0

        for term in all_terms:
            entries = _compute_term_wtf_map(index, term, field_weights, field_b, avg_lens)
            if not entries:
                continue

            term_blocks: List[BlockMeta] = []
            max_wtf_overall = 0.0
            for start in range(0, len(entries), block_size):
                chunk = entries[start : start + block_size]
                doc_ids = [d for d, _ in chunk]
                wtfs = [w for _, w in chunk]
                max_doc = doc_ids[-1]
                max_wtf = max(wtfs)
                if max_wtf > max_wtf_overall:
                    max_wtf_overall = max_wtf

                encoded_docs = encode_sorted_gaps(doc_ids)
                packed_wtfs = struct.pack(f"<{len(wtfs)}f", *wtfs)

                offset = len(buf)
                buf.extend(encoded_docs)
                buf.extend(packed_wtfs)

                term_blocks.append(
                    BlockMeta(
                        offset=offset,
                        doc_bytes_len=len(encoded_docs),
                        doc_count=len(doc_ids),
                        max_doc_id=max_doc,
                        max_wtf=float(max_wtf),
                    )
                )
                raw_int32 += len(doc_ids) * 4
                comp_doc_bytes += len(encoded_docs)
                wtf_bytes += len(packed_wtfs)

            blocks_by_term[term] = term_blocks
            term_max_wtf[term] = float(max_wtf_overall)

        seg = cls(
            block_size=block_size,
            data=bytes(buf),
            blocks_by_term=blocks_by_term,
            term_max_wtf=term_max_wtf,
        )
        seg._raw_int32_bytes = raw_int32
        seg._compressed_doc_bytes = comp_doc_bytes
        seg._wtf_bytes = wtf_bytes
        return seg

    def save(self, directory: Path) -> int:
        """Persist binary segment (``postings.bin``) and directory (``postings_dir.json``)."""
        directory.mkdir(parents=True, exist_ok=True)
        bin_path = directory / "postings.bin"
        dir_path = directory / "postings_dir.json"

        raw_bytes = bytes(self._mmap[:]) if self._mmap is not None else self._data
        bin_path.write_bytes(raw_bytes)

        directory_payload = {
            "version": 1,
            "block_size": self.block_size,
            "raw_int32_bytes": self._raw_int32_bytes,
            "compressed_doc_bytes": self._compressed_doc_bytes,
            "wtf_bytes": self._wtf_bytes,
            "term_max_wtf": self._term_max_wtf,
            "blocks": {
                term: [
                    [b.offset, b.doc_bytes_len, b.doc_count, b.max_doc_id, round(b.max_wtf, 6)]
                    for b in blist
                ]
                for term, blist in self._blocks.items()
            },
        }
        dir_path.write_text(json.dumps(directory_payload, separators=(",", ":")), encoding="utf-8")
        return bin_path.stat().st_size + dir_path.stat().st_size

    @classmethod
    def load(cls, directory: Path, use_mmap: bool = True) -> Optional["BinaryPostingsSegment"]:
        """Load a persisted binary segment using ``mmap`` for zero-copy block reads."""
        bin_path = directory / "postings.bin"
        dir_path = directory / "postings_dir.json"
        if not bin_path.exists() or not dir_path.exists():
            return None

        payload = json.loads(dir_path.read_text(encoding="utf-8"))
        blocks_by_term: Dict[str, List[BlockMeta]] = {}
        for term, raw_list in payload.get("blocks", {}).items():
            blocks_by_term[term] = [
                BlockMeta(
                    offset=int(item[0]),
                    doc_bytes_len=int(item[1]),
                    doc_count=int(item[2]),
                    max_doc_id=int(item[3]),
                    max_wtf=float(item[4]),
                )
                for item in raw_list
            ]

        term_max_wtf = {t: float(v) for t, v in payload.get("term_max_wtf", {}).items()}
        block_size = int(payload.get("block_size", DEFAULT_BLOCK_SIZE))

        if use_mmap and bin_path.stat().st_size > 0:
            fh = bin_path.open("rb")
            mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
            if mm[: len(MAGIC)] != MAGIC:
                mm.close()
                fh.close()
                raise ValueError("Invalid postings.bin magic header")
            seg = cls(
                block_size=block_size,
                blocks_by_term=blocks_by_term,
                term_max_wtf=term_max_wtf,
                bin_path=bin_path,
                mmap_obj=mm,
                file_handle=fh,
            )
        else:
            raw = bin_path.read_bytes()
            if raw[: len(MAGIC)] != MAGIC:
                raise ValueError("Invalid postings.bin magic header")
            seg = cls(
                block_size=block_size,
                data=raw,
                blocks_by_term=blocks_by_term,
                term_max_wtf=term_max_wtf,
                bin_path=bin_path,
            )

        seg._raw_int32_bytes = int(payload.get("raw_int32_bytes", 0))
        seg._compressed_doc_bytes = int(payload.get("compressed_doc_bytes", 0))
        seg._wtf_bytes = int(payload.get("wtf_bytes", 0))
        return seg

    def stats(self) -> Dict[str, object]:
        doc_ratio = (
            (self._raw_int32_bytes / self._compressed_doc_bytes)
            if self._compressed_doc_bytes > 0
            else 1.0
        )
        raw_total = self._raw_int32_bytes + self._wtf_bytes
        comp_total = self._compressed_doc_bytes + self._wtf_bytes
        saved_pct = ((1.0 - comp_total / raw_total) * 100.0) if raw_total > 0 else 0.0
        return {
            "enabled": True,
            "mmapped": self.is_mmapped,
            "block_size": self.block_size,
            "terms": self.term_count,
            "total_blocks": self._total_blocks,
            "total_postings": self._total_postings,
            "segment_bytes": self.total_bytes,
            "doc_id_compression_ratio": round(doc_ratio, 2),
            "space_saved_pct": round(saved_pct, 1),
        }
