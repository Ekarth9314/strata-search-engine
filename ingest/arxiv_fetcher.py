"""Live ArXiv CS paper fetcher using the public ArXiv Atom API.

Fetches papers politely (respecting ArXiv's 3-second recommendation between
paginated requests) and writes canonical JSONL records compatible with
``strata.models.Document``.
"""

from __future__ import annotations

import json
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import List

import httpx

from strata.models import Document

ARXIV_API_URL = "https://export.arxiv.org/api/query"
ATOM_NS = {"atom": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}

DEFAULT_CATEGORIES: List[str] = [
    "cs.IR",  # Information Retrieval
    "cs.CL",  # Computation and Language
    "cs.LG",  # Machine Learning
    "cs.AI",  # Artificial Intelligence
    "cs.DB",  # Databases
    "cs.DC",  # Distributed Computing
    "cs.SE",  # Software Engineering
]


def _parse_atom_feed(xml_text: str) -> List[Document]:
    root = ET.fromstring(xml_text)
    docs: List[Document] = []

    for entry in root.findall("atom:entry", ATOM_NS):
        raw_id = (entry.findtext("atom:id", default="", namespaces=ATOM_NS) or "").strip()
        if not raw_id:
            continue
        short_id = raw_id.rsplit("/", 1)[-1]
        title = " ".join((entry.findtext("atom:title", default="", namespaces=ATOM_NS) or "").split())
        abstract = " ".join(
            (entry.findtext("atom:summary", default="", namespaces=ATOM_NS) or "").split()
        )
        if not title or not abstract:
            continue

        authors = [
            " ".join((a.findtext("atom:name", default="", namespaces=ATOM_NS) or "").split())
            for a in entry.findall("atom:author", ATOM_NS)
        ]
        authors = [a for a in authors if a]

        categories = []
        for cat in entry.findall("atom:category", ATOM_NS):
            term = cat.attrib.get("term", "").strip()
            if term and term not in categories:
                categories.append(term)

        published = (entry.findtext("atom:published", default="", namespaces=ATOM_NS) or "").strip()
        year = int(published[:4]) if len(published) >= 4 and published[:4].isdigit() else None

        docs.append(
            Document(
                doc_id=f"arxiv:{short_id}",
                title=title,
                body=abstract,
                url=raw_id,
                authors=authors[:12],
                categories=categories[:5],
                tags=categories[:3],
                source="arxiv",
                year=year,
                published_at=published[:10],
            )
        )
    return docs


def fetch_arxiv_papers(
    categories: List[str] | None = None,
    per_category: int = 100,
    batch_size: int = 100,
    delay_seconds: float = 3.0,
) -> List[Document]:
    """Fetch real CS papers across multiple ArXiv categories, deduplicated by doc_id."""
    cats = categories or DEFAULT_CATEGORIES
    seen: set[str] = set()
    collected: List[Document] = []

    with httpx.Client(
        timeout=30.0,
        headers={"User-Agent": "StrataSearch/0.1 (educational search engine project)"},
        follow_redirects=True,
    ) as client:
        for cat in cats:
            start = 0
            fetched_for_cat = 0
            while fetched_for_cat < per_category:
                size = min(batch_size, per_category - fetched_for_cat)
                params = {
                    "search_query": f"cat:{cat}",
                    "start": start,
                    "max_results": size,
                    "sortBy": "submittedDate",
                    "sortOrder": "descending",
                }
                resp = client.get(ARXIV_API_URL, params=params)
                resp.raise_for_status()
                batch = _parse_atom_feed(resp.text)
                if not batch:
                    break
                for doc in batch:
                    if doc.doc_id not in seen:
                        seen.add(doc.doc_id)
                        collected.append(doc)
                fetched_for_cat += len(batch)
                start += len(batch)
                print(f"[arxiv] {cat}: fetched {fetched_for_cat}/{per_category} (total unique: {len(collected)})")
                if len(batch) < size:
                    break
                if fetched_for_cat < per_category:
                    time.sleep(delay_seconds)
            if cat != cats[-1]:
                time.sleep(delay_seconds)

    return collected


def save_jsonl(docs: List[Document], path: Path) -> int:
    """Write documents to a JSONL file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for doc in docs:
            fh.write(json.dumps(doc.model_dump(), ensure_ascii=False) + "\n")
    return len(docs)


def load_jsonl(path: Path) -> List[Document]:
    """Load documents from a JSONL file."""
    docs: List[Document] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            docs.append(Document(**json.loads(stripped)))
    return docs
