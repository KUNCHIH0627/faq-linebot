"""知識庫管理 API（都需要 ADMIN_TOKEN）：上傳教材、看切出來的段落、算向量、停用不想讓機器人用的段落。

流程（後台「知識庫」頁面就是照這個順序呼叫）：
  1. POST /documents?filename=web.md&course=WEB   body 直接放檔案內容 → 切段並存起來（不呼叫 AI）
  2. POST /documents/{id}/embed                   分批算向量，回傳還剩幾段，頁面據此畫進度條
  3. 機器人就可以根據這份教材回答了（POST /ask 可以試跑）

上傳用「檔案內容直接當 request body」而不是 multipart 表單：這樣不需要多裝 python-multipart，
瀏覽器的 fetch(url, {method: "POST", body: file}) 一行就送得出去，curl 用 --data-binary @檔案。
"""
import logging

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel
from sqlalchemy import func
from sqlalchemy.orm import Session

from ..core import config
from ..core.database import get_db
from ..core.security import require_admin
from ..models.knowledge import Chunk, Document
from ..services import ai, bot, ingest, knowledge, vectorstore

logger = logging.getLogger("kb")
router = APIRouter(tags=["knowledge"])
admin = Depends(require_admin)

PREVIEW_CHARS = 120


class ChunkPatch(BaseModel):
    is_active: bool


def _get_document(db: Session, document_id: int) -> Document:
    doc = db.get(Document, document_id)
    if not doc:
        raise HTTPException(status_code=404, detail="找不到這份文件")
    return doc


def _document_json(doc: Document, stats: dict | None = None) -> dict:
    s = stats or {"chunks": 0, "active": 0, "embedded": 0}
    return {
        "document_id": doc.document_id,
        "filename": doc.filename,
        "course": {"code": doc.course.code, "name": doc.course.name} if doc.course else None,
        "byte_size": doc.byte_size,
        "line_count": doc.line_count,
        "content_hash": doc.content_hash[:12],
        "chunk_params": doc.chunk_params,
        "uploaded_at": doc.uploaded_at.isoformat() if doc.uploaded_at else None,
        **s,
    }


def _chunk_json(c: Chunk, full: bool = False) -> dict:
    out = {
        "chunk_id": c.chunk_id,
        "chunk_index": c.chunk_index,
        "path": list(c.heading_path or []),
        "label": knowledge.label(c),
        "start_line": c.start_line,
        "end_line": c.end_line,
        "char_count": c.char_count,
        "has_code": c.has_code,
        "is_active": c.is_active,
        "has_embedding": c.embedding is not None,
    }
    if full:
        out["text"] = c.text
        out["document"] = c.document.filename
        out["source"] = knowledge.source_line(c)
    else:
        out["preview"] = " ".join(c.text.split())[:PREVIEW_CHARS]
    return out


# ───────────────────────── 狀態 ─────────────────────────


@router.get("/knowledge/status", dependencies=[admin])
def status(db: Session = Depends(get_db)):
    """機器人現在用什麼回答、向量放哪裡、門檻是多少。後台「知識庫」頁面最上面的那排。"""
    total = db.query(func.count(Chunk.chunk_id)).scalar()
    active = db.query(func.count(Chunk.chunk_id)).filter(Chunk.is_active.is_(True)).scalar()
    return {
        "mode": "documents" if bot.uses_documents(db) else "faq",
        "configured_mode": config.knowledge_mode(),
        "vector": vectorstore.info(),
        "ai_enabled": ai.get_provider() is not None,
        "embed_model": config.embed_model_label(),
        "embed_dim": config.embed_dim(),
        "documents": db.query(func.count(Document.document_id)).scalar(),
        "chunks_total": total,
        "chunks": active,
        "chunks_embedded": vectorstore.count_embedded(db),
        "candidates": config.chunk_candidates(),
        "top_k": config.chunk_top_k(),
        "thresholds": {
            "answer": config.chunk_threshold(),
            "suggest": config.chunk_suggest_threshold(),
            "lexical": config.lexical_threshold(),
        },
        "chunk_params": ingest.default_params(),
        "max_upload_bytes": config.max_upload_bytes(),
    }


# ───────────────────────── 文件 ─────────────────────────


@router.get("/documents", dependencies=[admin])
def list_documents(db: Session = Depends(get_db)):
    stats = knowledge.document_stats(db)
    docs = db.query(Document).order_by(Document.document_id).all()
    return [_document_json(d, stats.get(d.document_id)) for d in docs]


@router.post("/documents", status_code=201, dependencies=[admin])
async def upload_document(
    request: Request,
    filename: str = Query(..., min_length=1, max_length=300, description="原始檔名，例如 web.md"),
    course: str | None = Query(None, description="課程代碼，例如 WEB（要先存在）"),
    replace: bool = Query(False, description="同檔名但內容不同時，用新版取代舊版"),
    db: Session = Depends(get_db),
):
    """body 直接放 md 檔案的內容（UTF-8）。只負責存檔與切段，不呼叫 AI；接著再呼叫 /documents/{id}/embed 算向量。"""
    limit = config.max_upload_bytes()
    too_big = HTTPException(status_code=413, detail=f"檔案太大了（上限 {limit // 1024} KB）")
    declared = request.headers.get("content-length", "")
    if declared.isdigit() and int(declared) > limit:
        raise too_big
    body = bytearray()
    async for part in request.stream():
        body.extend(part)
        if len(body) > limit:
            raise too_big
    try:
        result = await run_in_threadpool(
            ingest.save_document, db, filename=filename, raw=bytes(body), course_code=course or None, replace=replace
        )
    except ingest.IngestError as e:
        raise HTTPException(status_code=e.status, detail=e.message)
    doc = result.document
    return {
        **_document_json(doc, {"chunks": result.chunk_count, "active": result.chunk_count, "embedded": 0}),
        "empty_sections": [" › ".join(p) for p in result.empty_sections],
        "warnings": result.warnings,
        "replaced": result.replaced,
    }


@router.get("/documents/{document_id}", dependencies=[admin])
def get_document(
    document_id: int,
    offset: int = Query(0, ge=0),
    limit: int = Query(500, ge=1, le=2000),
    db: Session = Depends(get_db),
):
    doc = _get_document(db, document_id)
    chunks = (
        db.query(Chunk)
        .filter(Chunk.document_id == document_id)
        .order_by(Chunk.chunk_index)
        .offset(offset)
        .limit(limit)
        .all()
    )
    return {
        **_document_json(doc, knowledge.document_stats(db).get(document_id)),
        "chunk_list": [_chunk_json(c) for c in chunks],
    }


@router.delete("/documents/{document_id}", status_code=204, dependencies=[admin])
def delete_document(document_id: int, db: Session = Depends(get_db)):
    """連同它的段落（含向量）與這些段落的檢索紀錄一起刪掉。"""
    if not ingest.delete_document(db, document_id):
        raise HTTPException(status_code=404, detail="找不到這份文件")


@router.post("/documents/{document_id}/embed", dependencies=[admin])
def embed_document(
    document_id: int,
    limit: int = Query(50, ge=1, le=200, description="這次最多算幾段（一次請求算一批，頁面重複呼叫到 remaining 變 0）"),
    reset: bool = Query(False, description="先清掉這份文件所有向量再重算（換了 embedding 模型或維度時用）"),
    db: Session = Depends(get_db),
):
    _get_document(db, document_id)
    provider = ai.get_provider()
    if not provider:
        raise HTTPException(status_code=409, detail="沒有設定 GEMINI_API_KEY（或 SEARCH_MODE=keyword），無法計算向量")
    try:
        if reset:
            knowledge.reset_embeddings(db, document_id)
        updated, remaining = knowledge.embed_chunks(db, provider, document_id=document_id, limit=limit)
    except ai.AIError as e:
        raise HTTPException(status_code=502, detail=f"計算向量失敗：{e}")
    total = db.query(func.count(Chunk.chunk_id)).filter(Chunk.document_id == document_id).scalar()
    return {"updated": updated, "remaining": remaining, "total": total}


# ───────────────────────── 段落 ─────────────────────────


@router.get("/chunks/{chunk_id}", dependencies=[admin])
def get_chunk(chunk_id: int, db: Session = Depends(get_db)):
    chunk = db.get(Chunk, chunk_id)
    if not chunk:
        raise HTTPException(status_code=404, detail="找不到這個段落")
    return _chunk_json(chunk, full=True)


@router.patch("/chunks/{chunk_id}", dependencies=[admin])
def patch_chunk(chunk_id: int, data: ChunkPatch, db: Session = Depends(get_db)):
    """停用／啟用一個段落。停用的段落不會被檢索到（例如只給老師看的內容）。向量不用重算。"""
    chunk = db.get(Chunk, chunk_id)
    if not chunk:
        raise HTTPException(status_code=404, detail="找不到這個段落")
    chunk.is_active = data.is_active
    db.commit()
    return _chunk_json(chunk)
