"""Delta (gap) + Variable-Byte (VByte) posting-list compression.

Classic Lucene/Google inverted-index compression:
1. Sort ascending doc IDs / positions and store differences (gaps): ``[d0, d1-d0, d2-d1, ...]``.
2. Encode each non-negative gap in 7-bit chunks with MSB=1 as the terminating byte.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Sequence


def vbyte_encode_int(n: int) -> bytearray:
    """Encode a single non-negative integer using Variable-Byte encoding."""
    if n < 0:
        raise ValueError("VByte encoding requires non-negative integers")
    out = bytearray()
    while True:
        byte = n & 0x7F
        n >>= 7
        if n == 0:
            out.append(byte | 0x80)  # High bit marks final byte
            break
        out.append(byte)
    return out


def encode_sorted_gaps(values: Sequence[int]) -> bytes:
    """Delta-encode a sorted sequence of non-negative integers into VByte bytes."""
    if not values:
        return b""
    buf = bytearray()
    prev = 0
    for val in values:
        gap = val - prev
        if gap < 0:
            raise ValueError("Sequence must be sorted in non-decreasing order")
        prev = val
        buf.extend(vbyte_encode_int(gap))
    return bytes(buf)


def decode_sorted_gaps(data: bytes) -> List[int]:
    """Decode VByte delta-encoded bytes back into sorted integer list."""
    if not data:
        return []
    out: List[int] = []
    prev = 0
    curr = 0
    shift = 0
    for byte in data:
        curr |= (byte & 0x7F) << shift
        if byte & 0x80:
            val = prev + curr
            out.append(val)
            prev = val
            curr = 0
            shift = 0
        else:
            shift += 7
    return out


def measure_postings_compression(
    postings: Dict[str, Dict[str, Dict[int, List[int]]]],
) -> Dict[str, float | int]:
    """Compare raw int32 posting-list size vs. Delta + VByte compressed size."""
    raw_bytes = 0
    compressed_bytes = 0
    total_ints = 0

    for field_map in postings.values():
        for doc_map in field_map.values():
            if not doc_map:
                continue
            doc_ids = sorted(doc_map.keys())
            raw_bytes += len(doc_ids) * 4
            total_ints += len(doc_ids)
            compressed_bytes += len(encode_sorted_gaps(doc_ids))

            for pos_list in doc_map.values():
                if pos_list:
                    sorted_pos = sorted(pos_list)
                    raw_bytes += len(sorted_pos) * 4
                    total_ints += len(sorted_pos)
                    compressed_bytes += len(encode_sorted_gaps(sorted_pos))

    ratio = (raw_bytes / compressed_bytes) if compressed_bytes > 0 else 1.0
    saved_pct = (1.0 - compressed_bytes / raw_bytes) * 100.0 if raw_bytes > 0 else 0.0
    return {
        "total_integers": total_ints,
        "raw_int32_bytes": raw_bytes,
        "vbyte_delta_bytes": compressed_bytes,
        "compression_ratio": round(ratio, 2),
        "space_saved_pct": round(saved_pct, 1),
    }
