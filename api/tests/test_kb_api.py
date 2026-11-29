"""知識庫的管理 API 與後台「知識庫」頁面。"""
from pathlib import Path

import pytest

from app.models.knowledge import Chunk, Document

from .kbsupport import (  # noqa: F401  fixtures
    JOIN,
    SAMPLE_MD,
    add_document,
    chunk_id,
    kb,
    provider,
    small_chunks,
)


def upload(client, md=SAMPLE_MD, name="w03.md", **params):
    params = {"filename": name, **params}
    return client.post("/api/documents", params=params, content=md.encode("utf-8"))


# ───────────────────────── 權限 ─────────────────────────


@pytest.mark.parametrize(
    "method,path",
    [
        ("get", "/api/knowledge/status"), ("get", "/api/documents"), ("post", "/api/documents?filename=a.md"),
        ("get", "/api/documents/1"), ("delete", "/api/documents/1"), ("post", "/api/documents/1/embed"),
        ("get", "/api/chunks/1"), ("patch", "/api/chunks/1"), ("get", "/api/analytics/top-chunks"),
    ],
)
def test_knowledge_endpoints_require_admin_token(anon_client, method, path):
    assert getattr(anon_client, method)(path).status_code == 401


def test_kb_page_needs_no_login_but_contains_no_secret(anon_client):
    r = anon_client.get("/admin/kb")
    assert r.status_code == 200 and "知識庫" in r.text
    assert 'const BASE = "";' in r.text and "__BASE__" not in r.text
    assert "default-src 'self'" in r.headers["content-security-policy"]
    assert "test-admin-token" not in r.text


def test_kb_page_uses_no_innerhtml():
    """教材內容與使用者的問題都會顯示在這個頁面，一律用 textContent，避免被塞入可執行的程式碼。"""
    html = (Path(__file__).parent.parent / "app" / "static" / "kb.html").read_text(encoding="utf-8")
    assert "innerHTML" not in html and "outerHTML" not in html and "insertAdjacentHTML" not in html


def test_admin_page_links_to_the_kb_page():
    html = (Path(__file__).parent.parent / "app" / "static" / "admin.html").read_text(encoding="utf-8")
    assert "/admin/kb" in html


# ───────────────────────── 上傳 ─────────────────────────


def test_upload_returns_summary_and_stores_chunks(client, db, small_chunks):
    r = upload(client, course="WEB")
    assert r.status_code == 201
    d = r.json()
    assert d["filename"] == "w03.md" and d["course"] == {"code": "WEB", "name": "網頁程式設計"}
    assert d["chunks"] == 4 and d["active"] == 4 and d["embedded"] == 0
    assert d["empty_sections"] == [] and d["warnings"] == [] and d["replaced"] is None
    assert d["line_count"] == len(SAMPLE_MD.splitlines()) and len(d["content_hash"]) == 12
    assert db.query(Document).count() == 1 and db.query(Chunk).count() == 4


def test_upload_reports_sections_without_content(client, small_chunks):
    r = upload(client, md=SAMPLE_MD + "\n## 4.1 還沒寫\n\n## 4.2 也還沒寫\n", name="draft.md")
    assert r.status_code == 201 and r.json()["empty_sections"] == [
        "W03 資料庫與環境 › 4.1 還沒寫", "W03 資料庫與環境 › 4.2 也還沒寫"
    ]


def test_upload_rejections_have_friendly_messages(client, small_chunks):
    assert upload(client, name="notes.pdf").status_code == 422
    assert upload(client, md="   ").status_code == 422
    r = client.post("/api/documents?filename=a.md", content="中文".encode("big5"))
    assert r.status_code == 422 and "UTF-8" in r.json()["detail"]
    r = upload(client, course="NOPE")
    assert r.status_code == 422 and "NOPE" in r.json()["detail"]
    assert client.post("/api/documents", content=b"# x").status_code == 422  # 沒給檔名


def test_upload_duplicate_and_replace_flow(client, db, small_chunks):
    assert upload(client).status_code == 201
    dup = upload(client, name="copy.md")
    assert dup.status_code == 409 and "已經上傳過" in dup.json()["detail"]

    changed = SAMPLE_MD.replace("遲交扣分", "遲交不收")
    clash = upload(client, md=changed)
    assert clash.status_code == 409 and "取代" in clash.json()["detail"]
    ok = upload(client, md=changed, replace="true")
    assert ok.status_code == 201 and ok.json()["replaced"] == "w03.md"
    assert db.query(Document).count() == 1


def test_upload_too_large_is_rejected(client, monkeypatch):
    monkeypatch.setenv("MAX_UPLOAD_BYTES", "2048")
    r = client.post("/api/documents?filename=big.md", content=("# 標題\n" + "字" * 3000).encode("utf-8"))
    assert r.status_code == 413 and "上限 2 KB" in r.json()["detail"]
    r = client.post("/api/documents?filename=big.md", content=b"x" * 5000, headers={"content-length": "5000"})
    assert r.status_code == 413


# ───────────────────────── 文件與段落 ─────────────────────────


def test_list_and_detail(client, kb):
    docs = client.get("/api/documents").json()
    assert len(docs) == 1 and docs[0]["chunks"] == 4 and docs[0]["embedded"] == 4

    d = client.get(f"/api/documents/{kb.document_id}").json()
    assert d["filename"] == "w03.md" and len(d["chunk_list"]) == 4
    first = d["chunk_list"][0]
    assert first["path"] == ["W03 資料庫與環境", "1.3 環境安裝"] and first["has_code"] is True
    assert first["start_line"] < first["end_line"] and first["has_embedding"] and first["is_active"]
    assert first["preview"].startswith("使用 pip 安裝 FastAPI") and "\n" not in first["preview"]
    assert len(client.get(f"/api/documents/{kb.document_id}?limit=2").json()["chunk_list"]) == 2
    assert client.get("/api/documents/999").status_code == 404


def test_chunk_detail_has_full_text_and_source(client, db, kb):
    c = client.get(f"/api/chunks/{chunk_id(db, JOIN)}").json()
    assert c["text"].startswith("JOIN 用來把兩張資料表") and c["document"] == "w03.md"
    assert c["source"] == "📖 出處：【網頁程式設計】W03 資料庫與環境 › 2.1 JOIN 的用法"
    assert client.get("/api/chunks/999").status_code == 404


def test_disable_chunk_hides_it_from_the_bot_without_recomputing_vectors(client, db, kb, provider):
    cid = chunk_id(db, JOIN)
    r = client.patch(f"/api/chunks/{cid}", json={"is_active": False})
    assert r.status_code == 200 and r.json()["is_active"] is False and r.json()["has_embedding"] is True
    reply = client.post("/api/ask", json={"text": "JOIN 是什麼"}).json()
    assert cid not in [c["chunk_id"] for c in reply["chunks"]]
    assert client.get("/api/knowledge/status").json()["chunks"] == 3  # 啟用中的段落少了一個
    client.patch(f"/api/chunks/{cid}", json={"is_active": True})
    assert client.post("/api/ask", json={"text": "JOIN 是什麼"}).json()["chunks"][0]["chunk_id"] == cid
    assert client.patch("/api/chunks/999", json={"is_active": True}).status_code == 404
    assert client.patch(f"/api/chunks/{cid}", json={}).status_code == 422


def test_delete_document(client, db, kb):
    assert client.delete(f"/api/documents/{kb.document_id}").status_code == 204
    assert db.query(Chunk).count() == 0
    assert client.delete(f"/api/documents/{kb.document_id}").status_code == 404


# ───────────────────────── 算向量 ─────────────────────────


def test_embed_endpoint_reports_progress_batch_by_batch(client, db, small_chunks, provider):
    doc_id = upload(client).json()["document_id"]
    first = client.post(f"/api/documents/{doc_id}/embed?limit=3").json()
    assert first == {"updated": 3, "remaining": 1, "total": 4}
    second = client.post(f"/api/documents/{doc_id}/embed?limit=3").json()
    assert second == {"updated": 1, "remaining": 0, "total": 4}
    assert client.post(f"/api/documents/{doc_id}/embed").json() == {"updated": 0, "remaining": 0, "total": 4}
    docs = client.get("/api/documents").json()
    assert docs[0]["embedded"] == 4


def test_embed_reset_recomputes_everything(client, db, kb, provider):
    r = client.post(f"/api/documents/{kb.document_id}/embed?reset=true&limit=50").json()
    assert r == {"updated": 4, "remaining": 0, "total": 4}
    assert len([c for c in provider.calls if c[0] == "embed"]) == 1


def test_embed_endpoint_errors(client, db, small_chunks, provider, monkeypatch):
    doc_id = upload(client).json()["document_id"]
    assert client.post("/api/documents/999/embed").status_code == 404
    provider.fail_embed = True
    r = client.post(f"/api/documents/{doc_id}/embed")
    assert r.status_code == 502 and "計算向量失敗" in r.json()["detail"]
    from app.services import ai

    monkeypatch.setattr(ai, "get_provider", lambda: None)
    r = client.post(f"/api/documents/{doc_id}/embed")
    assert r.status_code == 409 and "GEMINI_API_KEY" in r.json()["detail"]


# ───────────────────────── 狀態與試跑 ─────────────────────────


def test_status_describes_how_the_bot_works(client, kb):
    s = client.get("/api/knowledge/status").json()
    assert s["mode"] == "documents" and s["configured_mode"] == "auto"
    assert s["documents"] == 1 and s["chunks"] == 4 and s["chunks_total"] == 4 and s["chunks_embedded"] == 4
    assert s["vector"]["backend"] == "python" and s["ai_enabled"] is True
    assert s["candidates"] == 10 and s["top_k"] == 3
    assert s["thresholds"] == {"answer": 0.25, "suggest": 0.15, "lexical": 0.5}
    assert s["chunk_params"] == {"max_chars": 150, "overlap_chars": 0, "min_chars": 0}


def test_status_before_any_upload_says_faq_mode(client):
    s = client.get("/api/knowledge/status").json()
    assert s["mode"] == "faq" and s["documents"] == 0 and s["chunks"] == 0


def test_ask_in_documents_mode_shows_the_retrieval(client, db, kb):
    d = client.post("/api/ask", json={"text": "JOIN 是什麼"}).json()
    assert d["source"] == "documents" and d["answered"] and d["method"] == "rag" and d["used_llm"]
    assert d["reply"].startswith("這是 AI 產生的回答") and "📖 出處" in d["reply"]
    top = d["chunks"][0]
    assert top["chunk_id"] == chunk_id(db, JOIN) and top["rank"] == 1 and top["used"] is True
    assert top["path"] == "W03 資料庫與環境 › 2.1 JOIN 的用法" and top["document"] == "w03.md"
    assert [c["score"] for c in d["chunks"]] == sorted((c["score"] for c in d["chunks"]), reverse=True)
    assert d["thresholds"] == {"answer": 0.25, "suggest": 0.15} and d["vector_backend"] == "python"
    # 舊版後台頁面讀的欄位還在，所以不用改也不會壞
    assert d["keyword"] == {"status": "n/a", "items": []}
    assert d["rag"]["enabled"] is True and d["rag"]["items"][0]["question"] == top["label"]
    assert db.query(Chunk).count() == 4 and not client.get("/api/analytics/recent").json()  # 試跑不寫紀錄


def test_ask_when_the_bot_falls_back_marks_lexical(client, kb, provider):
    provider.fail_embed = True
    d = client.post("/api/ask", json={"text": "怎麼安裝 FastAPI"}).json()
    assert d["method"] == "lexical" and d["answered"] and d["rag"]["enabled"] is False
    assert d["thresholds"]["answer"] == 0.5 and d["notes"] and d["used_llm"] is False


def test_public_ask_uses_the_same_flow_and_exposes_only_section_names(anon_client, db, kb, provider):
    r = anon_client.post("/api/public/ask", json={"text": "JOIN 是什麼"})
    d = r.json()
    assert r.status_code == 200 and set(d) == {"reply", "answered", "method", "used_llm", "references"}
    assert d["references"] == [{"question": "W03 資料庫與環境 › 2.1 JOIN 的用法", "courses": ["網頁程式設計"]}]
    lost = anon_client.post("/api/public/ask", json={"text": "學校餐廳幾點開"}).json()
    assert lost["answered"] is False and lost["references"]  # 沒答出來時列出相近的章節


def test_health_reports_the_vector_backend(anon_client):
    h = anon_client.get("/api/health").json()
    assert h["status"] == "ok" and h["vector_backend"] == "python"
