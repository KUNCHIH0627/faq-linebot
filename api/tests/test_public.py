"""對外首頁與公開 API：不用登入，但不能洩漏後台資料、也不能被拿來燒光 Gemini 額度。"""
import pytest

from app.models.faq import Chat

from .kbsupport import SAMPLE_MD, add_document, chunk_id, kb, provider, small_chunks  # noqa: F401  fixtures
from .test_bot import post_message


def test_home_page_is_public_html(anon_client):
    r = anon_client.get("/")
    assert r.status_code == 200 and "text/html" in r.headers["content-type"]
    assert "課程 FAQ 小幫手" in r.text and "const BASE = \"\";" in r.text
    assert "__BASE__" not in r.text and "__TITLE__" not in r.text
    assert "default-src 'self'" in r.headers["content-security-policy"]
    assert "test-admin-token" not in r.text


def test_home_title_is_configurable_and_escaped(anon_client, monkeypatch):
    monkeypatch.setenv("SITE_TITLE", "<script>alert(1)</script>")
    html = anon_client.get("/").text
    assert "<script>alert(1)</script>" not in html and "&lt;script&gt;" in html


def test_home_page_uses_no_innerhtml():
    from pathlib import Path

    html = (Path(__file__).parent.parent / "app" / "static" / "home.html").read_text(encoding="utf-8")
    assert "innerHTML" not in html and "outerHTML" not in html and "insertAdjacentHTML" not in html


# ---------------- info / faqs ----------------

def test_public_info(anon_client):
    d = anon_client.get("/api/public/info").json()
    assert d["title"] == "課程 FAQ 小幫手" and d["faq_count"] == 10
    assert {c["code"]: c["faq_count"] for c in d["courses"]} == {"DB": 6, "WEB": 5}  # 作業那則兩門課都算
    assert d["ask_enabled"] is True and d["line_add_url"] is None
    # 只能有這些欄位：公開的端點不能順手多洩漏後台資料
    assert set(d) == {
        "title", "mode", "courses", "faq_count", "documents", "chunks", "samples",
        "ask_enabled", "ai_enabled", "line_add_url", "max_question_chars",
    }
    assert d["mode"] == "faq" and d["documents"] == 0 and d["chunks"] == 0
    assert len(d["samples"]) == 4  # FAQ 模式有內建的範例問題


def test_public_faqs_only_active_and_no_internal_fields(anon_client, db):
    from app.models.faq import Faq

    db.query(Faq).filter(Faq.question == "什麼是 JOIN？").update({Faq.is_active: False})
    db.commit()
    faqs = anon_client.get("/api/public/faqs").json()
    assert len(faqs) == 9 and "什麼是 JOIN？" not in [f["question"] for f in faqs]
    assert set(faqs[0]) == {"faq_id", "question", "answer", "courses"}  # 不含向量、關鍵字


# ---------------- 試問 ----------------

def test_public_ask_works_without_login_and_writes_nothing(anon_client, db):
    r = anon_client.post("/api/public/ask", json={"text": "請問 JOIN 是什麼"})
    assert r.status_code == 200
    d = r.json()
    assert d["answered"] is True and "INNER JOIN" in d["reply"]
    assert d["references"][0]["question"] == "什麼是 JOIN？"
    assert set(d) == {"reply", "answered", "method", "used_llm", "references"}  # 沒有 notes（內部錯誤訊息）
    assert db.query(Chat).count() == 0


def test_public_ask_not_found(anon_client):
    d = anon_client.post("/api/public/ask", json={"text": "學校餐廳幾點開"}).json()
    assert d["answered"] is False and "找不到" in d["reply"]


def test_public_ask_with_rag(anon_client, fake_ai):
    d = anon_client.post("/api/public/ask", json={"text": "什麼是 JOIN？"}).json()
    assert d["method"] == "rag" and d["used_llm"] is True and "這是 AI 產生的回答" in d["reply"]


def test_public_ask_validation(anon_client, monkeypatch):
    assert anon_client.post("/api/public/ask", json={"text": "   "}).status_code == 422
    assert anon_client.post("/api/public/ask", json={"text": "a" * 301}).status_code == 422
    assert anon_client.post("/api/public/ask", json={}).status_code == 422


def test_public_ask_can_be_disabled(anon_client, monkeypatch):
    monkeypatch.setenv("PUBLIC_ASK_ENABLED", "false")
    assert anon_client.post("/api/public/ask", json={"text": "join"}).status_code == 403
    assert anon_client.get("/api/public/info").json()["ask_enabled"] is False


def test_public_ask_per_ip_limit(anon_client, monkeypatch):
    monkeypatch.setenv("PUBLIC_ASK_PER_MIN", "2")
    h1, h2 = {"X-Forwarded-For": "1.1.1.1"}, {"X-Forwarded-For": "2.2.2.2"}
    codes = [anon_client.post("/api/public/ask", json={"text": "join"}, headers=h1).status_code for _ in range(3)]
    assert codes == [200, 200, 429]
    assert anon_client.post("/api/public/ask", json={"text": "join"}, headers=h2).status_code == 200  # 別人不受影響


def test_public_ask_global_daily_cap(anon_client, monkeypatch):
    monkeypatch.setenv("PUBLIC_ASK_PER_DAY", "3")
    monkeypatch.setenv("PUBLIC_ASK_PER_MIN", "100")
    codes = [anon_client.post("/api/public/ask", json={"text": "join"}, headers={"X-Forwarded-For": f"9.9.9.{i}"}).status_code
             for i in range(5)]
    assert codes == [200, 200, 200, 429, 429]


def test_proxy_headers_can_be_ignored(anon_client, monkeypatch):
    monkeypatch.setenv("TRUST_PROXY_HEADERS", "false")
    monkeypatch.setenv("PUBLIC_ASK_PER_MIN", "1")
    a = anon_client.post("/api/public/ask", json={"text": "join"}, headers={"X-Forwarded-For": "1.1.1.1"}).status_code
    b = anon_client.post("/api/public/ask", json={"text": "join"}, headers={"X-Forwarded-For": "2.2.2.2"}).status_code
    assert (a, b) == (200, 429)  # 不信任標頭 → 都算同一個來源


def test_line_bot_limit_is_independent_of_web_limit(anon_client, client, sent, monkeypatch):
    monkeypatch.setenv("PUBLIC_ASK_PER_MIN", "1")
    anon_client.post("/api/public/ask", json={"text": "join"})
    assert anon_client.post("/api/public/ask", json={"text": "join"}).status_code == 429
    post_message(client, "join")
    assert "INNER JOIN" in sent[0][1]  # LINE 不受網頁限流影響


# ---------------- QR code ----------------

def test_qr_404_without_url(anon_client):
    assert anon_client.get("/api/public/line-qr.svg").status_code == 404


def test_qr_svg_when_url_set(anon_client, monkeypatch):
    monkeypatch.setenv("LINE_ADD_FRIEND_URL", "https://lin.ee/abc123")
    r = anon_client.get("/api/public/line-qr.svg")
    assert r.status_code == 200 and r.headers["content-type"].startswith("image/svg+xml")
    assert b"<svg" in r.content
    assert anon_client.get("/api/public/info").json()["line_add_url"] == "https://lin.ee/abc123"


@pytest.mark.parametrize("bad", ["javascript:alert(1)", "http://evil.example", "lin.ee/abc"])
def test_only_https_add_friend_url_accepted(anon_client, monkeypatch, bad):
    monkeypatch.setenv("LINE_ADD_FRIEND_URL", bad)
    assert anon_client.get("/api/public/info").json()["line_add_url"] is None
    assert anon_client.get("/api/public/line-qr.svg").status_code == 404


# ---------------- 教材模式：首頁不再拿 AI 產生的 FAQ 當知識來源 ----------------

def test_home_page_text_follows_the_mode(anon_client, db, small_chunks, provider):
    assert 'data-mode="faq"' in anon_client.get("/").text
    add_document(db)
    page = anon_client.get("/").text
    assert 'data-mode="documents"' in page and "__MODE__" not in page


def test_public_info_in_documents_mode(anon_client, kb, monkeypatch):
    d = anon_client.get("/api/public/info").json()
    assert (d["mode"], d["documents"], d["chunks"], d["faq_count"]) == ("documents", 1, 4, 0)
    assert d["samples"] == []  # 教材模式不用內建的（資料庫主題）範例，免得問了答不出來
    monkeypatch.setenv("SITE_SAMPLES", " 什麼是 JOIN？ | 作業怎麼繳交 ||" + "|".join(f"問題{i}" for i in range(10)))
    samples = anon_client.get("/api/public/info").json()["samples"]
    assert samples[:2] == ["什麼是 JOIN？", "作業怎麼繳交"] and len(samples) == 6  # 去掉空白與空項目，最多 6 個


def test_old_faqs_are_not_listed_publicly_in_documents_mode(anon_client, db, small_chunks, provider):
    assert len(anon_client.get("/api/public/faqs").json()) == 10
    add_document(db)
    assert anon_client.get("/api/public/faqs").json() == []  # 老師不要 AI 產生的 FAQ 當資料來源，首頁也不該把它們當成知識列出來


def test_public_sections_list_titles_and_counts_but_never_the_text(anon_client, db, kb):
    assert anon_client.get("/api/public/sections").json() == [
        {"title": "W03 資料庫與環境", "course": "網頁程式設計", "chunks": 4}
    ]
    add_document(db, "這份教材一開始沒有標題，只有一段文字內容，需要夠長才不會被當成空段落。", name="intro.md", course=None)
    rows = anon_client.get("/api/public/sections").json()
    assert rows[1] == {"title": "intro.md", "course": None, "chunks": 1}  # 沒有標題的內容用檔名
    assert "JOIN 用來把" not in anon_client.get("/api/public/sections").text  # 只有章節名稱，沒有教材內文


def test_public_sections_skip_disabled_chunks(anon_client, client, db, kb):
    client.patch(f"/api/chunks/{chunk_id(db, 1)}", json={"is_active": False})  # 只給老師看的段落
    assert anon_client.get("/api/public/sections").json()[0]["chunks"] == 3
    assert anon_client.get("/api/public/info").json()["chunks"] == 3


def test_public_sections_are_empty_in_faq_mode(anon_client):
    assert anon_client.get("/api/public/sections").json() == []
