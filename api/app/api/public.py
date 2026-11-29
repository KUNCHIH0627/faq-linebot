"""不需要登入的公開端點：給對外首頁用（專案介紹、FAQ 瀏覽、網頁版試問、LINE 加好友 QR）。

因為任何人都打得到，所以：
  - 只回傳「本來就要給學生看的內容」（FAQ、課程），不含對話紀錄、使用者、統計
  - 「試問」會呼叫 Gemini（花額度），所以有每個 IP 的限制和全站每日上限，且不寫入任何紀錄
  - 內部錯誤訊息（例如 Gemini 的錯誤內容）不會回傳給訪客
"""
import io

import segno
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import Response
from sqlalchemy import func
from sqlalchemy.orm import Session

from ..core import config
from ..core.database import get_db
from ..models.faq import Course, Faq, FaqCourse
from ..models.knowledge import Chunk, Document
from ..schemas.faq import AskRequest
from ..services import ai, bot, knowledge, ratelimit

router = APIRouter(prefix="/public", tags=["public"])

MAX_PUBLIC_QUESTION = 300
DEFAULT_FAQ_SAMPLES = ["JOIN 是什麼", "怎麼交報告", "兩個資料表怎麼連在一起", "考試考哪些"]  # 只用在舊的 FAQ 模式


def client_ip(request: Request) -> str:
    """訪客的 IP。放在 Cloudflare / 反向代理後面時，真正的 IP 在標頭裡。
    （標頭可以被偽造，所以這只是「防誤用」；真正保護額度的是全站每日上限。）"""
    if config.trust_proxy_headers():
        for header in ("cf-connecting-ip", "x-forwarded-for"):
            value = request.headers.get(header)
            if value:
                return value.split(",")[0].strip()[:64]
    return request.client.host if request.client else "unknown"


@router.get("/info")
def info(db: Session = Depends(get_db)):
    docs_mode = bot.uses_documents(db)
    counts = dict(
        db.query(FaqCourse.course_id, func.count(FaqCourse.faq_id))
        .join(Faq, Faq.faq_id == FaqCourse.faq_id)
        .filter(Faq.is_active.is_(True))
        .group_by(FaqCourse.course_id)
        .all()
    )
    courses = db.query(Course).order_by(Course.course_id).all()
    return {
        "title": config.site_title(),
        # documents：根據老師上傳的教材回答（舊的 FAQ 不會被用到，所以首頁也不列出它們）；faq：舊的 FAQ 模式
        "mode": "documents" if docs_mode else "faq",
        "courses": [{"code": c.code, "name": c.name, "faq_count": counts.get(c.course_id, 0)} for c in courses],
        "faq_count": 0 if docs_mode else db.query(func.count(Faq.faq_id)).filter(Faq.is_active.is_(True)).scalar(),
        "documents": db.query(func.count(Document.document_id)).scalar() if docs_mode else 0,
        "chunks": db.query(func.count(Chunk.chunk_id)).filter(Chunk.is_active.is_(True)).scalar() if docs_mode else 0,
        "samples": config.site_samples() or ([] if docs_mode else DEFAULT_FAQ_SAMPLES),
        "ask_enabled": config.public_ask_enabled(),
        "ai_enabled": ai.get_provider() is not None,
        "line_add_url": config.line_add_friend_url() or None,
        "max_question_chars": MAX_PUBLIC_QUESTION,
    }


@router.get("/faqs")
def faqs(db: Session = Depends(get_db)):
    if bot.uses_documents(db):  # 教材模式：舊的 FAQ 不是知識來源，不公開列出
        return []
    rows = db.query(Faq).filter(Faq.is_active.is_(True)).order_by(Faq.faq_id).all()
    return [
        {
            "faq_id": f.faq_id,
            "question": f.question,
            "answer": f.answer,
            "courses": [{"code": c.code, "name": c.name} for c in f.courses],
        }
        for f in rows
    ]


@router.get("/sections")
def sections(db: Session = Depends(get_db)):
    """教材模式下，首頁顯示「目前收錄哪些教材」：只給最上層章節的名稱與段落數，不含教材內文。
    被管理者停用的段落不算（例如只給老師看的內容）。FAQ 模式回傳空清單。"""
    if not bot.uses_documents(db):
        return []
    rows = (
        db.query(Chunk.document_id, Chunk.heading_path)
        .join(Document, Document.document_id == Chunk.document_id)
        .filter(Chunk.is_active.is_(True))
        .order_by(Chunk.document_id, Chunk.chunk_index)
        .all()
    )
    docs = {d.document_id: d for d in db.query(Document).all()}
    out: dict[tuple, dict] = {}  # 依第一次出現的順序排列
    for document_id, path in rows:
        doc = docs[document_id]
        title = (path or [None])[0] or doc.filename  # 第一個標題之前的內容沒有標題，就用檔名
        item = out.setdefault(
            (document_id, title),
            {"title": title, "course": doc.course.name if doc.course else None, "chunks": 0},
        )
        item["chunks"] += 1
    return list(out.values())


@router.post("/ask")
def ask(data: AskRequest, request: Request, db: Session = Depends(get_db)):
    """網頁版試問：和 LINE 同一套流程，但不寫入對話紀錄、不認識使用者。"""
    if not config.public_ask_enabled():
        raise HTTPException(status_code=403, detail="目前沒有開放網頁版試問，請用 LINE 提問。")
    text = data.text.strip()
    if not text:
        raise HTTPException(status_code=422, detail="請輸入問題")
    if len(text) > MAX_PUBLIC_QUESTION:
        raise HTTPException(status_code=422, detail=f"問題請在 {MAX_PUBLIC_QUESTION} 字以內")
    if not ratelimit.allow(f"web:{client_ip(request)}", config.public_ask_per_min()):
        raise HTTPException(status_code=429, detail="問得有點快，請稍等一分鐘再試。")
    if not ratelimit.allow("web:all", config.public_ask_per_day(), window=86400.0):
        raise HTTPException(status_code=429, detail="今天的網頁試問額度用完了，明天再來，或直接用 LINE 提問。")

    out = bot.answer(db, text)
    if out.source == "documents":
        # 用教材回答：參考資料是教材段落，顯示章節名稱與課程
        chunk_refs = out.chunk_hits if out.answered else out.chunk_suggestions
        references = []
        for c in (db.get(Chunk, h.chunk_id) for h in chunk_refs[: config.chunk_top_k()]):
            course = c.document.course
            references.append({"question": knowledge.label(c), "courses": [course.name] if course else []})
    else:
        refs = out.hits if out.answered else out.suggestions
        references = [
            {"question": f.question, "courses": [c.name for c in f.courses]}
            for f in (db.get(Faq, h.faq_id) for h in refs[: config.rag_top_k()])
        ]
    return {
        "reply": bot.render(db, out),
        "answered": out.answered,
        "method": out.method,
        "used_llm": out.used_llm,
        "references": references,
    }


@router.get("/line-qr.svg", include_in_schema=False)
def line_qr():
    url = config.line_add_friend_url()
    if not url:
        raise HTTPException(status_code=404, detail="沒有設定 LINE_ADD_FRIEND_URL")
    buf = io.BytesIO()
    segno.make(url, error="m").save(buf, kind="svg", scale=8, border=2, dark="#14304a", xmldecl=False)
    return Response(buf.getvalue(), media_type="image/svg+xml", headers={"Cache-Control": "public, max-age=3600"})
