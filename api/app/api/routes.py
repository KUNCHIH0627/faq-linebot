import json
import logging

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request
from fastapi.concurrency import run_in_threadpool
from sqlalchemy import exists, func, text
from sqlalchemy.orm import Session

from ..core import config
from ..core.database import get_db
from ..core.security import require_admin
from ..models.faq import Chat, ChatFaq, Course, Faq, Member
from ..models.knowledge import ChatChunk, Chunk, Document
from ..schemas.faq import AskRequest, CourseCreate, CourseResponse, FaqCreate, FaqResponse
from ..services import ai, bot, knowledge, line, retriever, vectorstore
from ..services.faqs import UnknownCourseError, save_faq

logger = logging.getLogger("routes")
router = APIRouter()
admin = Depends(require_admin)


@router.get("/ping", tags=["system"])
def ping():
    return {"message": "pong"}


@router.get("/health", tags=["system"])
def health(db: Session = Depends(get_db)):
    """部署後給監控或 Docker 健康檢查用：資料庫連得上才回 200。"""
    try:
        db.execute(text("SELECT 1"))
    except Exception:
        raise HTTPException(status_code=503, detail="資料庫連不上")
    return {
        "status": "ok",
        "ai": ai.get_provider() is not None,
        "search_mode": config.search_mode(),
        "vector_backend": vectorstore.backend(),
    }


# ---------------- LINE webhook ----------------

@router.post("/webhook", tags=["line"])
async def line_webhook(
    request: Request,
    x_line_signature: str | None = Header(default=None),
    db: Session = Depends(get_db),
):
    if not line.get_secret():
        raise HTTPException(status_code=500, detail="伺服器沒有設定 LINE_CHANNEL_SECRET")

    body = await request.body()  # 簽章要對「原始 body」驗證，所以不能先轉成 JSON
    if not line.verify_signature(body, x_line_signature):
        raise HTTPException(status_code=400, detail="簽章錯誤")

    try:
        events = json.loads(body).get("events", [])
    except json.JSONDecodeError:
        raise HTTPException(status_code=400, detail="body 不是合法的 JSON")

    for event in events:  # LINE 按 Verify 時 events 是空的，直接回 200 即可
        user_id = event.get("source", {}).get("userId")
        kind = event.get("type")
        if kind == "message" and event.get("message", {}).get("type") == "text":
            if event.get("source", {}).get("type") == "user":  # 載入動畫只支援 1 對 1 聊天室
                await line.show_loading(user_id, config.line_loading_seconds())
            # 呼叫 Gemini 要等網路，放到執行緒裡跑，才不會卡住其他人的請求
            reply = await run_in_threadpool(bot.handle_text, db, user_id, event["message"]["text"])
            await line.reply_text(event["replyToken"], reply.text, chat_id=reply.chat_id)
        elif kind == "postback":
            msg = await run_in_threadpool(bot.handle_feedback, db, user_id, event.get("postback", {}).get("data", ""))
            if msg:
                await line.reply_text(event["replyToken"], msg)

    return {"status": "ok"}


# ---------------- 課程 ----------------

@router.get("/courses", response_model=list[CourseResponse], tags=["faq"])
def list_courses(db: Session = Depends(get_db)):
    return [CourseResponse(code=c.code, name=c.name) for c in db.query(Course).order_by(Course.course_id)]


@router.post("/courses", response_model=CourseResponse, status_code=201, tags=["faq"], dependencies=[admin])
def create_course(data: CourseCreate, db: Session = Depends(get_db)):
    if db.query(Course).filter(Course.code == data.code).first():
        raise HTTPException(status_code=409, detail=f"課程代碼 {data.code} 已經存在")
    db.add(Course(code=data.code, name=data.name))
    db.commit()
    return CourseResponse(code=data.code, name=data.name)


# ---------------- FAQ CRUD ----------------

def to_response(faq: Faq) -> FaqResponse:
    return FaqResponse(
        faq_id=faq.faq_id,
        question=faq.question,
        answer=faq.answer,
        is_active=faq.is_active,
        courses=[CourseResponse(code=c.code, name=c.name) for c in faq.courses],
        keywords=[{"word": link.keyword.word, "weight": link.weight} for link in faq.keyword_links],
        has_embedding=faq.embedding is not None,
        since=faq.since,
    )


def refresh_embeddings(db: Session) -> None:
    """FAQ 新增或修改後，順手把缺的向量補上。失敗不影響存檔，之後按「重新計算向量」補即可。"""
    provider = ai.get_provider()
    if not provider:
        return
    try:
        retriever.ensure_embeddings(db, provider)
    except ai.AIError as e:
        logger.warning("FAQ 已儲存，但向量還沒算好：%s", e)


def write_faq(db: Session, faq: Faq, data: FaqCreate) -> Faq:
    try:
        save_faq(
            db,
            faq,
            question=data.question,
            answer=data.answer,
            is_active=data.is_active,
            course_codes=data.course_codes,
            keywords=[(k.word, k.weight) for k in data.keywords],
        )
    except UnknownCourseError as e:
        db.rollback()
        raise HTTPException(status_code=422, detail=str(e))
    db.commit()
    refresh_embeddings(db)
    db.refresh(faq)
    return faq


def get_faq_or_404(db: Session, faq_id: int) -> Faq:
    faq = db.get(Faq, faq_id)
    if not faq:
        raise HTTPException(status_code=404, detail="FAQ not found")
    return faq


@router.post("/faqs", response_model=FaqResponse, status_code=201, tags=["faq"], dependencies=[admin])
def create_faq(data: FaqCreate, db: Session = Depends(get_db)):
    return to_response(write_faq(db, Faq(), data))


@router.get("/faqs", response_model=list[FaqResponse], tags=["faq"], dependencies=[admin])
def list_faqs(course: str | None = None, db: Session = Depends(get_db)):
    """course 填課程代碼（例如 DB），會列出掛在這門課底下的所有 FAQ。"""
    q = db.query(Faq)
    if course:
        q = q.filter(Faq.courses.any(Course.code == course))
    return [to_response(f) for f in q.order_by(Faq.faq_id).all()]


@router.get("/faqs/{faq_id}", response_model=FaqResponse, tags=["faq"], dependencies=[admin])
def get_faq(faq_id: int, db: Session = Depends(get_db)):
    return to_response(get_faq_or_404(db, faq_id))


@router.put("/faqs/{faq_id}", response_model=FaqResponse, tags=["faq"], dependencies=[admin])
def update_faq(faq_id: int, data: FaqCreate, db: Session = Depends(get_db)):
    return to_response(write_faq(db, get_faq_or_404(db, faq_id), data))


@router.delete("/faqs/{faq_id}", status_code=204, tags=["faq"], dependencies=[admin])
def delete_faq(faq_id: int, db: Session = Depends(get_db)):
    """真的刪除（連同 faq_course、faq_keyword、chat_faq）。想保留統計就改用 PUT 把 is_active 設成 false。"""
    db.delete(get_faq_or_404(db, faq_id))
    db.commit()


@router.post("/admin/reindex", tags=["admin"], dependencies=[admin])
def reindex(force: bool = False, db: Session = Depends(get_db)):
    """重新計算 FAQ 的語意向量。force=true 全部重算（換了 embedding 模型時用）；否則只補沒有向量的。"""
    provider = ai.get_provider()
    if not provider:
        raise HTTPException(status_code=409, detail="沒有設定 GEMINI_API_KEY（或 SEARCH_MODE=keyword），無法計算向量")
    try:
        return {"updated": retriever.ensure_embeddings(db, provider, force=force)}
    except ai.AIError as e:
        raise HTTPException(status_code=502, detail=f"呼叫 Gemini 失敗：{e}")


# ---------------- 問問看（試跑，不寫入資料庫） ----------------

def _items(db: Session, hits) -> list[dict]:
    out = []
    for h in hits or []:
        faq = db.get(Faq, h.faq_id)
        out.append({"faq_id": h.faq_id, "question": faq.question, "score": round(h.score, 3)})
    return out


def ask_documents_payload(db: Session, out: bot.Outcome) -> dict:
    """用教材回答時的試跑結果。保留 keyword／rag 兩個欄位的形狀，舊版後台頁面不用改也能顯示。"""
    used = {h.chunk_id for h in out.chunk_hits}
    chunks = []
    for rank, h in enumerate(out.chunk_ranked, start=1):
        c = db.get(Chunk, h.chunk_id)
        chunks.append(
            {
                "chunk_id": c.chunk_id,
                "document": c.document.filename,
                "path": " › ".join(c.heading_path or []),
                "label": knowledge.label(c),
                "lines": f"{c.start_line}-{c.end_line}",
                "rank": rank,
                "score": round(h.score, 3),
                "used": h.chunk_id in used,
            }
        )
    lexical = out.method == "lexical"
    answer_bar = config.lexical_threshold() if lexical else config.chunk_threshold()
    suggest_bar = answer_bar * 0.6 if lexical else config.chunk_suggest_threshold()
    return {
        "reply": bot.render(db, out),
        "answered": out.answered,
        "method": out.method,
        "source": "documents",
        "used_llm": out.used_llm,
        "notes": out.notes,
        "thresholds": {"answer": answer_bar, "suggest": suggest_bar},
        "keyword": {"status": "n/a", "items": []},
        "rag": {
            "enabled": not lexical and bool(out.chunk_ranked),
            "items": [{"faq_id": c["chunk_id"], "question": c["label"], "score": c["score"]} for c in chunks[:5]],
        },
        "chunks": chunks,
        "vector_backend": vectorstore.backend(),
    }


@router.post("/ask", tags=["admin"], dependencies=[admin])
def ask(data: AskRequest, db: Session = Depends(get_db)):
    """跟 LINE 完全相同的判斷流程，但不寫入對話紀錄。回傳「關鍵字」與「RAG」兩種方法的結果，方便對照。"""
    out = bot.answer(db, data.text.strip())
    if out.source == "documents":
        return ask_documents_payload(db, out)
    kw = out.kw
    return {
        "reply": bot.render(db, out),
        "answered": out.answered,
        "method": out.method,
        "used_llm": out.used_llm,
        "notes": out.notes,
        "thresholds": {"answer": config.rag_threshold(), "suggest": config.rag_suggest_threshold()},
        "keyword": {
            "status": kw.status,
            "items": [
                {
                    "faq_id": c.faq_id,
                    "question": db.get(Faq, c.faq_id).question,
                    "score": c.score,
                    "hits": [k.word for k in c.hits],
                }
                for c in kw.candidates[:5]
            ],
        },
        "rag": {
            "enabled": out.rag_hits is not None,
            "items": _items(db, (out.rag_hits or [])[:5]),
        },
    }


# ---------------- 統計 ----------------

@router.get("/analytics/summary", tags=["analytics"], dependencies=[admin])
def summary(db: Session = Depends(get_db)):
    chats = db.query(func.count(Chat.chat_id)).scalar()
    # 「答出來」= 有 chat_faq 紀錄，或有被當成依據的 chat_chunk 紀錄（不論用哪種知識來源）
    answered_chats = db.query(ChatFaq.chat_id).union(db.query(ChatChunk.chat_id).filter(ChatChunk.used.is_(True)))
    answered = db.query(func.count()).select_from(answered_chats.subquery()).scalar()
    fb = {
        k: db.query(func.count()).select_from(ChatFaq).filter(ChatFaq.rank == 1, ChatFaq.is_helpful.is_(v)).scalar()
        + db.query(func.count()).select_from(ChatChunk).filter(ChatChunk.is_helpful.is_(v)).scalar()
        for k, v in (("helpful", True), ("not_helpful", False))
    }
    return {
        "knowledge": "documents" if bot.uses_documents(db) else "faq",
        "vector_backend": vectorstore.backend(),
        "documents": db.query(func.count(Document.document_id)).scalar(),
        "chunks": db.query(func.count(Chunk.chunk_id)).filter(Chunk.is_active.is_(True)).scalar(),
        "chunks_embedded": vectorstore.count_embedded(db),
        "faqs": db.query(func.count(Faq.faq_id)).filter(Faq.is_active.is_(True)).scalar(),
        "faqs_embedded": db.query(func.count(Faq.faq_id)).filter(Faq.is_active.is_(True), Faq.embedding.isnot(None)).scalar(),
        "members": db.query(func.count(Member.member_id)).scalar(),
        "chats": chats,
        "answered": answered,
        "answer_rate": round(answered / chats, 3) if chats else None,
        **fb,
        "ai_enabled": ai.get_provider() is not None,
        "search_mode": config.search_mode(),
    }


@router.get("/analytics/recent", tags=["analytics"], dependencies=[admin])
def recent(limit: int = Query(30, ge=1, le=200), db: Session = Depends(get_db)):
    """最近的對話：誰（匿名編號）問了什麼、機器人回了什麼、有沒有答出來。"""
    rows = db.query(Chat).order_by(Chat.chat_id.desc()).limit(limit).all()
    out = []
    for c in rows:
        best = (
            db.query(Faq.question, ChatFaq.score, ChatFaq.is_helpful)
            .join(ChatFaq, ChatFaq.faq_id == Faq.faq_id)
            .filter(ChatFaq.chat_id == c.chat_id, ChatFaq.rank == 1)
            .first()
        )
        if best is None:  # 教材問答：答案依據記在 chat_chunk
            ck = (
                db.query(Chunk, ChatChunk.score, ChatChunk.is_helpful)
                .join(ChatChunk, ChatChunk.chunk_id == Chunk.chunk_id)
                .filter(ChatChunk.chat_id == c.chat_id, ChatChunk.used.is_(True))
                .order_by(ChatChunk.rank)
                .first()
            )
            if ck is not None:
                best = (knowledge.label(ck[0]), ck[1], ck[2])
        out.append(
            {
                "chat_id": c.chat_id,
                "member_id": c.member_id,
                "question": c.question_text,
                "reply": c.answer_text,
                "answered": best is not None,
                "faq": best[0] if best else None,
                "score": best[1] if best else None,
                "is_helpful": best[2] if best else None,
                "since": c.since.isoformat() if c.since else None,
            }
        )
    return out


@router.get("/analytics/top-faqs", tags=["analytics"], dependencies=[admin])
def top_faqs(limit: int = Query(10, ge=1, le=50), db: Session = Depends(get_db)):
    """被當成最終答案（chat_faq.rank = 1）最多次的 FAQ。"""
    cnt = func.count(ChatFaq.chat_id)
    rows = (
        db.query(Faq, cnt.label("cnt"))
        .join(ChatFaq, ChatFaq.faq_id == Faq.faq_id)
        .filter(ChatFaq.rank == 1)
        .group_by(Faq.faq_id)
        .order_by(cnt.desc(), Faq.faq_id)
        .limit(limit)
        .all()
    )
    return [
        {
            "rank": i + 1,
            "faq_id": faq.faq_id,
            "question": faq.question,
            "courses": [c.name for c in faq.courses],
            "count": n,
        }
        for i, (faq, n) in enumerate(rows)
    ]


@router.get("/analytics/top-chunks", tags=["analytics"], dependencies=[admin])
def top_chunks(limit: int = Query(10, ge=1, le=50), db: Session = Depends(get_db)):
    """被當成主要依據（chat_chunk 名次 1 且 used）最多次的教材段落。"""
    cnt = func.count(ChatChunk.chat_id)
    rows = (
        db.query(Chunk, cnt.label("cnt"))
        .join(ChatChunk, ChatChunk.chunk_id == Chunk.chunk_id)
        .filter(ChatChunk.rank == 1, ChatChunk.used.is_(True))
        .group_by(Chunk.chunk_id)
        .order_by(cnt.desc(), Chunk.chunk_id)
        .limit(limit)
        .all()
    )
    return [
        {"rank": i + 1, "chunk_id": c.chunk_id, "label": knowledge.label(c), "document": c.document.filename, "count": n}
        for i, (c, n) in enumerate(rows)
    ]


@router.get("/analytics/unanswered", tags=["analytics"], dependencies=[admin])
def unanswered(limit: int = Query(20, ge=1, le=100), db: Session = Depends(get_db)):
    """沒有任何 chat_faq 紀錄的提問（沒答出來），依出現次數排序：這就是下一批該補進 FAQ 的題目。"""
    cnt = func.count(Chat.chat_id)
    rows = (
        db.query(Chat.question_text, cnt.label("cnt"))
        .filter(
            ~exists().where(ChatFaq.chat_id == Chat.chat_id),
            ~exists().where((ChatChunk.chat_id == Chat.chat_id) & ChatChunk.used.is_(True)),
        )
        .group_by(Chat.question_text)
        .order_by(cnt.desc(), Chat.question_text)
        .limit(limit)
        .all()
    )
    return [{"question": r.question_text, "count": r.cnt} for r in rows]
