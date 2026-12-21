"""Append-only Write-Ahead Log (WAL) with CRC32 checksums for crash recovery.

Every live mutation (``UPSERT``, ``DELETE``, ``COMPACT``) is appended with a
timestamp, sequence number, and CRC32 integrity checksum before returning to
the caller. On restart, ``replay()`` recovers committed mutations while safely
skipping torn or corrupted tail entries.
"""

from __future__ import annotations

import json
import threading
import time
import zlib
from pathlib import Path
from typing import Dict, List, Literal, Tuple

from strata.models import Document

WalOp = Literal["UPSERT", "DELETE", "COMPACT"]


class WriteAheadLog:
    """Durable append-only mutation log with CRC32 corruption detection."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._seq = 0
        self._entries_since_checkpoint = 0

        if self.path.exists():
            valid, _corrupted = self.read_entries()
            if valid:
                self._seq = int(valid[-1]["seq"])
                self._entries_since_checkpoint = len(valid)

    @property
    def sequence(self) -> int:
        return self._seq

    @property
    def pending_entries(self) -> int:
        return self._entries_since_checkpoint

    def _compute_crc(self, payload_json: str) -> int:
        return zlib.crc32(payload_json.encode("utf-8")) & 0xFFFFFFFF

    def append(self, op: WalOp, doc: Document | None = None, doc_id: str | None = None) -> int:
        """Append a checksummed record to the WAL and return its sequence number."""
        with self._lock:
            self._seq += 1
            record = {
                "seq": self._seq,
                "ts": round(time.time(), 3),
                "op": op,
                "doc_id": doc.doc_id if doc is not None else doc_id,
                "doc": doc.model_dump() if doc is not None else None,
            }
            payload = json.dumps(record, separators=(",", ":"), ensure_ascii=False)
            crc = self._compute_crc(payload)
            line = json.dumps({"crc": crc, "payload": payload}, separators=(",", ":"))
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
                fh.flush()
            self._entries_since_checkpoint += 1
            return self._seq

    def read_entries(self) -> Tuple[List[Dict], int]:
        """Read and verify all WAL records. Returns ``(valid_records, corrupted_count)``."""
        if not self.path.exists():
            return [], 0
        valid: List[Dict] = []
        corrupted = 0
        with self.path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    envelope = json.loads(stripped)
                    expected_crc = int(envelope["crc"])
                    payload = str(envelope["payload"])
                    if self._compute_crc(payload) != expected_crc:
                        corrupted += 1
                        continue
                    valid.append(json.loads(payload))
                except Exception:
                    corrupted += 1
        return valid, corrupted

    def truncate(self) -> None:
        """Clear the WAL after a durable index checkpoint/snapshot."""
        with self._lock:
            if self.path.exists():
                self.path.write_text("", encoding="utf-8")
            self._entries_since_checkpoint = 0

    def stats(self) -> Dict[str, int | str]:
        size = self.path.stat().st_size if self.path.exists() else 0
        return {
            "path": str(self.path.name),
            "sequence": self._seq,
            "pending_entries": self._entries_since_checkpoint,
            "size_bytes": size,
        }
