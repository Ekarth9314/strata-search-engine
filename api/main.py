"""FastAPI REST API & static UI server for Strata Search."""

from __future__ import annotations

import hmac
import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Dict, List, Optional

import uvicorn
from fastapi import Depends, FastAPI, Header, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ingest.arxiv_fetcher import load_jsonl
from strata.engine import SearchEngine
from strata.models import (
    AnnMode,
    Document,
    IndexStats,
    QuantMode,
    SearchHit,
    SearchMode,
    SearchResponse,
    SuggestionItem,
)

ROOT = Path(__file__).resolve().parent.parent
WEB_DIR = ROOT / "web"
DATA_DIR = ROOT / "data"
INDEX_DIR = DATA_DIR / "index"
WAL_PATH = INDEX_DIR / "mutations.wal"
ARXIV_PATH = DATA_DIR / "arxiv_papers.jsonl"
SEED_PATH = DATA_DIR / "seed_papers.jsonl"
EVAL_REPORT_PATH = ROOT / "eval" / "latest_report.json"

_engine: Optional[SearchEngine] = None


def _admin_token() -> str:
    return os.getenv("STRATA_ADMIN_TOKEN", "")


def is_read_only() -> bool:
    """Public deployments set STRATA_READ_ONLY=1 so visitors cannot change the index."""
    return os.getenv("STRATA_READ_ONLY", "0") == "1" and not _admin_token()


def require_write_access(x_admin_token: Optional[str] = Header(default=None)) -> None:
    """Guard for endpoints that change the index.

    - ``STRATA_ADMIN_TOKEN`` set: the request must send it in ``X-Admin-Token``.
    - ``STRATA_READ_ONLY=1`` (and no token): all writes are refused.
    - Neither set (local development): writes are allowed.
    """
    token = _admin_token()
    if token:
        if not x_admin_token or not hmac.compare_digest(x_admin_token, token):
            raise HTTPException(status_code=401, detail="Admin token required")
        return
    if is_read_only():
        raise HTTPException(status_code=403, detail="This demo is read-only")


def get_engine() -> SearchEngine:
    global _engine
    if _engine is None:
        _engine = _bootstrap_engine()
    return _engine


def set_engine(engine: SearchEngine) -> None:
    """Allow tests or callers to inject a custom SearchEngine instance."""
    global _engine
    _engine = engine


def _bootstrap_engine() -> SearchEngine:
    backend = os.getenv("STRATA_VECTOR_BACKEND", "auto")
    if (INDEX_DIR / "inverted_index.json.gz").exists():
        return SearchEngine.load(INDEX_DIR, vector_backend=backend, wal_path=WAL_PATH)

    corpus_path = ARXIV_PATH if ARXIV_PATH.exists() else SEED_PATH
    docs = load_jsonl(corpus_path) if corpus_path.exists() else []
    engine = SearchEngine(vector_backend=backend, wal_path=WAL_PATH)
    if docs:
        engine.index_documents(docs)
        engine.replay_wal()
    return engine


@asynccontextmanager
async def lifespan(_app: FastAPI):
    get_engine()
    yield


app = FastAPI(
    title="Strata Search API",
    description="Hybrid BM25F + Semantic Search Engine built from scratch for Tech Docs & ArXiv CS Papers.",
    version="0.1.0",
    lifespan=lifespan,
)


class UpsertDocRequest(BaseModel):
    doc_id: str = Field(..., min_length=1)
    title: str = Field(..., min_length=1)
    body: str = Field(..., min_length=1)
    url: str = ""
    authors: List[str] = Field(default_factory=list)
    categories: List[str] = Field(default_factory=list)
    tags: List[str] = Field(default_factory=list)
    source: str = "custom"
    year: Optional[int] = None


class DocDetailResponse(BaseModel):
    document: Document
    similar: List[SearchHit]


@app.get("/api/health")
def health() -> Dict[str, object]:
    eng = get_engine()
    return {
        "status": "ok",
        "service": "strata-search",
        "active_docs": eng.index.active_doc_count,
        "vector_backend": eng.vector_index.backend_name,
        "read_only": is_read_only() or bool(_admin_token()),
    }


@app.get("/api/search", response_model=SearchResponse)
def search(
    q: str = Query(..., min_length=1, max_length=300, description="Search query"),
    mode: SearchMode = Query("adaptive", description="adaptive | hybrid | bm25 | vector | rerank"),
    page: int = Query(1, ge=1),
    page_size: int = Query(10, ge=1, le=50),
    category: Optional[List[str]] = Query(None, description="Filter by category (repeatable)"),
    source: Optional[str] = Query(None, description="Filter by source"),
    year_min: Optional[int] = Query(None, ge=1950, le=2100),
    year_max: Optional[int] = Query(None, ge=1950, le=2100),
    ann: bool = Query(False, description="Legacy shortcut for IVF ANN"),
    ann_mode: AnnMode = Query("hnsw", description="exact | ivf | hnsw"),
    quant: QuantMode = Query("fp32", description="fp32 | sq8 (INT8 scalar quantization)"),
    wand: bool = Query(True, description="Enable Block-Max WAND pruning over binary VByte postings"),
    mmr: bool = Query(False, description="Enable MMR diversity reranking"),
    expand: bool = Query(False, description="Enable PRF query expansion"),
    answer: bool = Query(True, description="Synthesize grounded extractive answer with citations"),
    spellcheck: bool = Query(True, description="Enable trigram spellcheck suggestions"),
) -> SearchResponse:
    eng = get_engine()
    return eng.search(
        query=q,
        mode=mode,
        page=page,
        page_size=page_size,
        categories=category,
        source=source,
        year_min=year_min,
        year_max=year_max,
        use_ann=ann,
        ann_mode=ann_mode,
        quant_mode=quant,
        use_wand=wand,
        mmr=mmr,
        expand=expand,
        include_answer=answer,
        spellcheck=spellcheck,
    )


@app.get("/api/suggest", response_model=List[SuggestionItem])
def suggest(
    q: str = Query(..., min_length=1, max_length=100),
    limit: int = Query(8, ge=1, le=20),
) -> List[SuggestionItem]:
    return get_engine().suggest(q, limit=limit)


@app.get("/api/facets")
def facets() -> Dict[str, Dict[str, int]]:
    return get_engine().index.facet_counts()


@app.get("/api/docs/{doc_id:path}", response_model=DocDetailResponse)
def get_doc(doc_id: str, similar_k: int = Query(5, ge=0, le=15)) -> DocDetailResponse:
    eng = get_engine()
    doc = eng.get_document(doc_id)
    if doc is None:
        raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found")
    similar = eng.find_similar(doc_id, top_k=similar_k) if similar_k > 0 else []
    return DocDetailResponse(document=doc, similar=similar)


@app.post("/api/docs", dependencies=[Depends(require_write_access)])
def add_doc(payload: UpsertDocRequest) -> Dict[str, object]:
    eng = get_engine()
    doc = Document(**payload.model_dump())
    internal_id = eng.add_document(doc)
    return {
        "status": "indexed",
        "doc_id": doc.doc_id,
        "internal_id": internal_id,
        "active_docs": eng.index.active_doc_count,
    }


@app.delete("/api/docs/{doc_id:path}", dependencies=[Depends(require_write_access)])
def delete_doc(doc_id: str) -> Dict[str, object]:
    eng = get_engine()
    ok = eng.delete_document(doc_id)
    if not ok:
        raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found")
    return {
        "status": "deleted",
        "doc_id": doc_id,
        "active_docs": eng.index.active_doc_count,
        "tombstones": eng.index.tombstone_count,
    }


@app.post("/api/index/compact", dependencies=[Depends(require_write_access)])
def compact_index() -> Dict[str, object]:
    eng = get_engine()
    reclaimed = eng.compact()
    return {
        "status": "compacted",
        "tombstones_reclaimed": reclaimed,
        "active_docs": eng.index.active_doc_count,
    }


@app.post("/api/index/checkpoint", dependencies=[Depends(require_write_access)])
def checkpoint_index() -> Dict[str, object]:
    eng = get_engine()
    disk_bytes = eng.save(INDEX_DIR)
    return {
        "status": "checkpointed",
        "disk_bytes": disk_bytes,
        "active_docs": eng.index.active_doc_count,
    }


@app.get("/api/stats", response_model=IndexStats)
def stats() -> IndexStats:
    return get_engine().stats()


@app.get("/api/eval")
def eval_report() -> Dict[str, object]:
    if not EVAL_REPORT_PATH.exists():
        return {"available": False, "message": "Run `python -m eval.run_eval` to generate metrics."}
    data = json.loads(EVAL_REPORT_PATH.read_text(encoding="utf-8"))
    data["available"] = True
    return data


# Serve the interactive web UI statically
if WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")


@app.get("/")
def root_ui():
    index_html = WEB_DIR / "index.html"
    if index_html.exists():
        return FileResponse(index_html)
    return {"service": "strata-search", "docs": "/docs"}


def run_server() -> None:
    port = int(os.getenv("PORT", "8000"))
    host = os.getenv("HOST", "0.0.0.0")
    uvicorn.run("api.main:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    run_server()
