"""BEIR-compatible dataset loader (SciFact, NFCorpus, FiQA, ArguAna, etc.).

Expected directory structure (standard BEIR archive format):
    beir_dir/
      corpus.jsonl       # {"_id": "...", "title": "...", "text": "...", "metadata": {...}}
      queries.jsonl      # {"_id": "...", "text": "..."}
      qrels/test.tsv     # query-id\tcorpus-id\tscore
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, List, Tuple

from strata.models import Document


def load_beir_dataset(
    beir_dir: Path,
    split: str = "test",
    max_docs: int = 0,
) -> Tuple[List[Document], List[dict]]:
    """Load a BEIR dataset directory into Strata ``Document`` and query/qrel dicts."""
    corpus_path = beir_dir / "corpus.jsonl"
    queries_path = beir_dir / "queries.jsonl"
    qrels_path = beir_dir / "qrels" / f"{split}.tsv"

    if not corpus_path.exists() or not queries_path.exists() or not qrels_path.exists():
        raise FileNotFoundError(
            f"Incomplete BEIR directory {beir_dir}. Expected corpus.jsonl, queries.jsonl, and qrels/{split}.tsv"
        )

    # Load qrels first so we can ensure all relevant docs are retained when max_docs is set
    qrels_by_qid: Dict[str, Dict[str, int]] = {}
    needed_doc_ids = set()
    with qrels_path.open("r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for row in reader:
            qid = str(row["query-id"])
            did = str(row["corpus-id"])
            score = int(float(row["score"]))
            if score > 0:
                qrels_by_qid.setdefault(qid, {})[did] = score
                needed_doc_ids.add(did)

    # Load corpus documents
    docs: List[Document] = []
    with corpus_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            obj = json.loads(line)
            did = str(obj["_id"])
            if max_docs > 0 and len(docs) >= max_docs and did not in needed_doc_ids:
                continue
            meta = obj.get("metadata") or {}
            docs.append(
                Document(
                    doc_id=did,
                    title=str(obj.get("title") or did)[:300],
                    body=str(obj.get("text") or ""),
                    url=str(meta.get("url", "")),
                    categories=[beir_dir.name],
                    source="beir",
                    metadata=meta,
                )
            )

    # Load queries that have at least one positive qrel
    queries: List[dict] = []
    with queries_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            obj = json.loads(line)
            qid = str(obj["_id"])
            if qid not in qrels_by_qid:
                continue
            queries.append(
                {
                    "id": qid,
                    "query": str(obj.get("text") or ""),
                    "qrels": qrels_by_qid[qid],
                }
            )

    return docs, queries
