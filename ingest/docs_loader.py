"""Local Markdown & plain-text technical documentation loader."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import List

from strata.models import Document

_HEADING_RE = re.compile(r"^(#{1,3})\s+(.+?)\s*$", re.MULTILINE)


def load_docs_from_directory(
    directory: Path,
    source: str = "docs",
    extensions: tuple[str, ...] = (".md", ".txt", ".rst"),
    min_chars: int = 80,
) -> List[Document]:
    """Recursively load & section-split local documentation files into Documents."""
    docs: List[Document] = []
    if not directory.exists():
        return docs

    for path in sorted(directory.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in extensions:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore").strip()
        if len(text) < min_chars:
            continue

        rel = path.relative_to(directory).as_posix()
        matches = list(_HEADING_RE.finditer(text))
        if not matches:
            doc_id = f"doc:{hashlib.blake2b(rel.encode('utf-8'), digest_size=6).hexdigest()}"
            docs.append(
                Document(
                    doc_id=doc_id,
                    title=path.stem.replace("_", " ").replace("-", " ").title(),
                    body=text,
                    url=f"file://{rel}",
                    categories=["docs"],
                    tags=[path.parent.name] if path.parent != directory else ["docs"],
                    source=source,
                )
            )
            continue

        for idx, match in enumerate(matches):
            title = match.group(2).strip()
            start = match.end()
            end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
            body = text[start:end].strip()
            if len(body) < min_chars:
                continue
            slug = f"{rel}#{idx}:{title}"
            doc_id = f"doc:{hashlib.blake2b(slug.encode('utf-8'), digest_size=6).hexdigest()}"
            docs.append(
                Document(
                    doc_id=doc_id,
                    title=f"{path.stem} — {title}",
                    body=body,
                    url=f"file://{rel}",
                    categories=["docs"],
                    tags=[path.stem.lower(), "documentation"],
                    source=source,
                )
            )
    return docs
