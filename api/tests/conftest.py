import base64
import hashlib
import hmac
import os

import dotenv

# 測試絕對不讀 api/.env：那是正式環境的設定（ROOT_PATH、LINE 加好友網址、EMBEDDING_PROVIDER、GEMINI_API_KEY…），
# 讀進來會讓測試結果因為「哪台電腦的 .env 長怎樣」而不同，甚至真的去呼叫 Gemini、花到額度。
# app 裡是用 `from dotenv import load_dotenv` 匯入的，所以要在 import app 之前把它換掉。
dotenv.load_dotenv = lambda *args, **kwargs: False

# 測試用：獨立的 SQLite、假的 LINE 金鑰（要在 import app 之前設定）
# 預設用獨立的 SQLite。想在真的 PostgreSQL 上跑測試：設 TEST_DATABASE_URL，
# 資料庫名稱必須以 _test 結尾（每個測試都會清空所有資料表，不能指到正式資料庫）
_test_url = os.getenv("TEST_DATABASE_URL", "sqlite:///./test_faq.db")
if not _test_url.startswith("sqlite") and not _test_url.split("?")[0].endswith("_test"):
    raise RuntimeError("TEST_DATABASE_URL 的資料庫名稱必須以 _test 結尾，避免誤刪正式資料。")
os.environ["DATABASE_URL"] = _test_url
os.environ["LINE_CHANNEL_SECRET"] = "test-secret"
os.environ["LINE_CHANNEL_ACCESS_TOKEN"] = "test-token"
os.environ["ADMIN_TOKEN"] = "test-admin-token"
os.environ.pop("GEMINI_API_KEY", None)  # 預設不接外部 AI：測試只跑關鍵字模式
os.environ["SEARCH_MODE"] = "auto"
os.environ["RATE_LIMIT_PER_MIN"] = "0"
# 向量引擎固定用 Python：測試結果不要因為資料庫剛好有沒有裝 pgvector 而不同（pgvector 的測試在 test_pgvector.py 自己打開）
os.environ["VECTOR_BACKEND"] = "python"

import pytest
from fastapi.testclient import TestClient

from app.core.database import Base, SessionLocal, engine
from app.main import app
from app.seed import seed
from app.services import line, ratelimit


@pytest.fixture(autouse=True)
def fresh_db():
    ratelimit.reset()
    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)
    db = SessionLocal()
    seed(db)
    db.close()
    yield


@pytest.fixture
def db():
    session = SessionLocal()
    yield session
    session.close()


@pytest.fixture
def client():
    """已帶管理 token 的 client（大部分 API 需要）。"""
    return TestClient(app, headers={"Authorization": "Bearer test-admin-token"})


@pytest.fixture
def anon_client():
    return TestClient(app)


@pytest.fixture
def sent(monkeypatch):
    """攔截要送給 LINE 的回覆，改成存到清單裡。"""
    box = []
    box_chat_ids.clear()

    async def fake_reply(reply_token, text, chat_id=None):
        box.append((reply_token, text))
        box_chat_ids.append(chat_id)

    monkeypatch.setattr(line, "reply_text", fake_reply)
    return box


box_chat_ids = []  # 對應 sent 裡每則回覆是否附了「有幫助／沒幫助」按鈕（chat_id）


def sign(body: bytes, secret: str = "test-secret") -> str:
    return base64.b64encode(hmac.new(secret.encode(), body, hashlib.sha256).digest()).decode()


@pytest.fixture
def fake_ai(monkeypatch, db):
    """打開 RAG：換成假的 Gemini，並先替所有 FAQ 算好向量。門檻調低，因為假向量只看字面重疊。"""
    from app.services import ai, retriever

    from .fakes import FakeProvider

    provider = FakeProvider()
    monkeypatch.setattr(ai, "get_provider", lambda: provider)
    monkeypatch.setenv("RAG_THRESHOLD", "0.3")
    monkeypatch.setenv("RAG_SUGGEST_THRESHOLD", "0.15")
    retriever.ensure_embeddings(db, provider)
    provider.calls.clear()
    return provider
