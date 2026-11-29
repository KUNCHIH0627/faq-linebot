import asyncio
import html
import json
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv

# 先載入 .env，確保 ROOT_PATH 等變數在建立 app 之前就緒
load_dotenv(Path(__file__).resolve().parent.parent / ".env")

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse

from . import models  # noqa: F401  讓資料表定義被載入
from .api import eval_router, kb_router, public_router, router as api_router
from .core import config
from .core.database import Base, SessionLocal, engine
from .services import ai, bot, knowledge, retriever, vectorstore

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"), format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("main")

# 啟動時自動建立不存在的資料表（已存在的不會動）
Base.metadata.create_all(bind=engine)
# 決定向量引擎：PostgreSQL 有 pgvector 就用（會建好 vector 欄位與 HNSW 索引），沒有就退回 Python 計算
vectorstore.ensure_schema(engine)
logger.info("向量引擎：%s", vectorstore.info())

ADMIN_HTML = (Path(__file__).parent / "static" / "admin.html").read_text(encoding="utf-8")
KB_HTML = (Path(__file__).parent / "static" / "kb.html").read_text(encoding="utf-8")
HOME_HTML = (Path(__file__).parent / "static" / "home.html").read_text(encoding="utf-8")
EVAL_HTML = (Path(__file__).parent / "static" / "eval.html").read_text(encoding="utf-8")

_SECURITY_HEADERS = {
    "Content-Security-Policy": "default-src 'self'; script-src 'self' 'unsafe-inline'; "
    "style-src 'self' 'unsafe-inline'; connect-src 'self'; img-src 'self' data:; frame-ancestors 'none'",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
}


def _embed_missing() -> None:
    """啟動後在背景把缺的向量補齊（FAQ 與教材段落；不阻擋伺服器啟動）。失敗只記 log。"""
    db = SessionLocal()
    try:
        try:
            n = vectorstore.sync(db)  # 後來才裝 pgvector 時，把 JSON 正本複製到 vector 欄位
            if n:
                logger.info("啟動時把 %d 段教材的向量同步到 pgvector", n)
        except Exception as e:  # noqa: BLE001
            logger.warning("同步 pgvector 失敗：%s", e)
        provider = ai.get_provider()
        if not provider:
            return
        try:
            n = retriever.ensure_embeddings(db, provider)
            if n:
                logger.info("啟動時補算了 %d 則 FAQ 的向量", n)
            total = 0
            while True:  # 教材段落：一批一批補到沒有為止
                done, remaining = knowledge.embed_chunks(db, provider, limit=50)
                total += done
                if not done or not remaining:
                    break
            if total:
                logger.info("啟動時補算了 %d 段教材的向量", total)
        except Exception as e:  # noqa: BLE001  背景工作不能讓伺服器掛掉
            logger.warning("啟動時計算向量失敗：%s", e)
    finally:
        db.close()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    task = asyncio.create_task(asyncio.to_thread(_embed_missing))
    yield
    task.cancel()


app = FastAPI(
    title="課程 FAQ LINE Bot",
    docs_url="/api/docs",
    openapi_url="/api/openapi.json",
    root_path=os.getenv("ROOT_PATH", ""),  # 放在學校反向代理後面時，Swagger 才找得到 openapi.json
    lifespan=lifespan,
)

app.include_router(api_router, prefix="/api")
app.include_router(kb_router, prefix="/api")
app.include_router(public_router, prefix="/api")
app.include_router(eval_router, prefix="/api")


@app.get("/", include_in_schema=False, response_class=HTMLResponse)
def home(request: Request):
    """對外首頁：專案介紹、網頁版試問、LINE 加好友、收錄的教材（或舊的 FAQ）。不需要登入。
    文案依模式不同（教材／FAQ），由伺服器先決定，頁面一打開就是對的，不會先閃過另一種說法。"""
    base = request.scope.get("root_path", "")
    mode = "faq"
    try:
        with SessionLocal() as db:
            mode = "documents" if bot.uses_documents(db) else "faq"
    except Exception:  # noqa: BLE001  資料庫一時連不上，首頁還是要打得開
        logger.warning("首頁判斷模式失敗，先用 FAQ 文案", exc_info=True)
    page = (
        HOME_HTML.replace("__BASE__", json.dumps(base))
        .replace("__TITLE__", html.escape(config.site_title()))
        .replace("__MODE__", mode)
    )
    return HTMLResponse(page, headers=_SECURITY_HEADERS)


@app.get("/admin", include_in_schema=False, response_class=HTMLResponse)
def admin_page(request: Request):
    """後台頁面本身不含任何資料（資料都要帶 token 才拿得到），所以這個網址不需要驗證。"""
    base = request.scope.get("root_path", "")
    return HTMLResponse(ADMIN_HTML.replace("__BASE__", json.dumps(base)), headers=_SECURITY_HEADERS)


@app.get("/admin/kb", include_in_schema=False, response_class=HTMLResponse)
def kb_page(request: Request):
    """知識庫管理頁（上傳教材、看切出來的段落、算向量、試問）。和 /admin 一樣，頁面本身不含資料，資料都要帶 token 才拿得到。"""
    base = request.scope.get("root_path", "")
    return HTMLResponse(KB_HTML.replace("__BASE__", json.dumps(base)), headers=_SECURITY_HEADERS)


@app.get("/admin/eval", include_in_schema=False, response_class=HTMLResponse)
def eval_page(request: Request):
    """實驗頁（上傳題庫、跑分、比較歷次成績）。和 /admin 一樣，頁面本身不含資料，資料都要帶 token 才拿得到。"""
    base = request.scope.get("root_path", "")
    return HTMLResponse(EVAL_HTML.replace("__BASE__", json.dumps(base)), headers=_SECURITY_HEADERS)
