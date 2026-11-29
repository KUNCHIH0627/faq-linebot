"""教材知識庫測試共用的東西：範例 md、小段落設定、假的 Gemini、上傳＋算向量的小工具。"""
import pytest

from app.models.knowledge import Document
from app.services import ai, ingest, knowledge

from .fakes import FakeProvider

# 4 個章節 → 在 SMALL_CHUNKS 設定下會切成 4 段：0 安裝、1 JOIN、2 正規化、3 作業
SAMPLE_MD = """# W03 資料庫與環境

## 1.3 環境安裝 {#install}

使用 pip 安裝 FastAPI：

```bash
pip install fastapi uvicorn
```

安裝後用 uvicorn 啟動伺服器，瀏覽 /api/docs 看 Swagger 文件。

## 2.1 JOIN 的用法

JOIN 用來把兩張資料表依共同欄位合併。INNER JOIN 只保留兩邊都對得上的資料，LEFT JOIN 保留左表全部資料。

## 2.2 正規化

正規化把資料表拆開，減少重複資料與更新異常，常見到第三正規化。

## 3.1 作業繳交

作業請推到 GitHub，並在 Moodle 繳交 repo 連結，遲交扣分。
"""

SMALL_CHUNKS = {"CHUNK_MAX_CHARS": "150", "CHUNK_OVERLAP_CHARS": "0", "CHUNK_MIN_CHARS": "0"}
INSTALL, JOIN, NORMAL, HOMEWORK = 0, 1, 2, 3  # chunk_index


@pytest.fixture
def small_chunks(monkeypatch):
    """切段參數調小，範例 md 才會切成 4 段（預設的 min=200 會把它們合併成一段）。"""
    for k, v in SMALL_CHUNKS.items():
        monkeypatch.setenv(k, v)


@pytest.fixture
def provider(monkeypatch):
    """打開向量檢索：換成假的 Gemini。假向量只看字面重疊，所以門檻調低（正確段落約 0.27～0.58，無關約 0.05～0.2）。"""
    p = FakeProvider()
    monkeypatch.setattr(ai, "get_provider", lambda: p)
    monkeypatch.setenv("CHUNK_THRESHOLD", "0.25")
    monkeypatch.setenv("CHUNK_SUGGEST_THRESHOLD", "0.15")
    return p


def add_document(db, md: str = SAMPLE_MD, name: str = "w03.md", course: str | None = "WEB", **kw) -> Document:
    return ingest.save_document(db, filename=name, raw=md.encode("utf-8"), course_code=course, **kw).document


def embed_all(db, prov) -> int:
    total = 0
    while True:
        done, remaining = knowledge.embed_chunks(db, prov, limit=50)
        total += done
        if not remaining:
            return total


@pytest.fixture
def kb(db, small_chunks, provider):
    """已上傳範例教材並算好向量的知識庫（4 段）。回傳 Document。"""
    doc = add_document(db)
    embed_all(db, provider)
    provider.calls.clear()
    return doc


def chunk_id(db, index: int, document_id: int | None = None) -> int:
    from app.models.knowledge import Chunk

    q = db.query(Chunk).filter(Chunk.chunk_index == index)
    if document_id is not None:
        q = q.filter(Chunk.document_id == document_id)
    return q.one().chunk_id
