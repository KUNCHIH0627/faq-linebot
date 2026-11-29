"""上線會用到的功能：管理權限、使用者、回饋按鈕、流量限制、後台頁面、Gemini 呼叫細節。"""
import json

import httpx
import pytest

from app.models.faq import Chat, ChatFaq, Member
from app.services import ai
from app.services.ai import AIError, GeminiProvider

from .conftest import box_chat_ids, sign
from .test_bot import post_message


def post_event(client, event):
    body = json.dumps({"events": [event]}).encode()
    return client.post("/api/webhook", content=body, headers={"X-Line-Signature": sign(body)})


# ---------------- 管理權限 ----------------

@pytest.mark.parametrize("method,path", [
    ("get", "/api/faqs"), ("post", "/api/faqs"), ("delete", "/api/faqs/1"), ("post", "/api/courses"),
    ("get", "/api/analytics/top-faqs"), ("get", "/api/analytics/unanswered"),
    ("get", "/api/analytics/summary"), ("get", "/api/analytics/recent"),
    ("post", "/api/ask"), ("post", "/api/admin/reindex"),
])
def test_admin_endpoints_require_token(anon_client, method, path):
    assert getattr(anon_client, method)(path).status_code == 401


def test_wrong_token_rejected(anon_client):
    r = anon_client.get("/api/faqs", headers={"Authorization": "Bearer nope"})
    assert r.status_code == 401


def test_admin_disabled_when_token_not_configured(anon_client, monkeypatch):
    monkeypatch.setenv("ADMIN_TOKEN", "")
    r = anon_client.get("/api/faqs", headers={"Authorization": "Bearer "})
    assert r.status_code == 503 and "ADMIN_TOKEN" in r.json()["detail"]


def test_public_endpoints_stay_public(anon_client):
    assert anon_client.get("/api/ping").status_code == 200
    assert anon_client.get("/api/courses").status_code == 200
    h = anon_client.get("/api/health").json()
    assert h["status"] == "ok" and h["ai"] is False


def test_create_course(client):
    assert client.post("/api/courses", json={"code": "OS", "name": "作業系統"}).status_code == 201
    assert client.post("/api/courses", json={"code": "OS", "name": "x"}).status_code == 409
    assert client.post("/api/faqs", json={"question": "Q", "answer": "A", "course_codes": ["OS"]}).status_code == 201


# ---------------- 後台頁面 ----------------

def test_admin_page_served_with_security_headers(anon_client):
    r = anon_client.get("/admin")
    assert r.status_code == 200 and "課程 FAQ 後台" in r.text
    assert "const BASE = \"\";" in r.text and "__BASE__" not in r.text
    assert "default-src 'self'" in r.headers["content-security-policy"]
    assert "ADMIN_TOKEN" in r.text  # 登入提示
    assert "test-admin-token" not in r.text  # 頁面本身不含任何祕密


def test_admin_page_uses_no_innerhtml():
    """LINE 使用者輸入的內容會顯示在後台，一律用 textContent，避免被塞入可執行的程式碼。"""
    from pathlib import Path

    html = (Path(__file__).parent.parent / "app" / "static" / "admin.html").read_text(encoding="utf-8")
    assert "innerHTML" not in html and "outerHTML" not in html and "insertAdjacentHTML" not in html


# ---------------- 使用者（Member） ----------------

def test_member_created_once_per_line_user(client, sent, db):
    post_message(client, "join", user="UA")
    post_message(client, "api", user="UA")
    post_message(client, "join", user="UB")
    assert db.query(Member).count() == 2
    ua = db.query(Member).filter(Member.line_user_id == "UA").one()
    assert db.query(Chat).filter(Chat.member_id == ua.member_id).count() == 2


def test_chat_without_user_id_has_no_member(client, sent, db):
    body = json.dumps({"events": [{"type": "message", "replyToken": "rt", "source": {},
                                   "message": {"type": "text", "text": "join"}}]}).encode()
    client.post("/api/webhook", content=body, headers={"X-Line-Signature": sign(body)})
    assert db.query(Member).count() == 0
    assert db.query(Chat).one().member_id is None


def test_deleting_member_keeps_chats(client, sent, db):
    post_message(client, "join", user="UA")
    db.delete(db.query(Member).one())
    db.commit()
    assert db.query(Chat).one().member_id is None


# ---------------- 有幫助／沒幫助 ----------------

def test_answered_reply_has_feedback_buttons(client, sent, db):
    post_message(client, "join")
    assert box_chat_ids == [db.query(Chat).one().chat_id]


def test_unanswered_reply_has_no_feedback_buttons(client, sent):
    post_message(client, "學校餐廳幾點開")
    assert box_chat_ids == [None]


def feedback(client, user, chat_id, value):
    return post_event(client, {"type": "postback", "replyToken": "rt", "source": {"userId": user},
                               "postback": {"data": f"fb:{chat_id}:{value}"}})


def test_feedback_updates_rank_one_only(client, sent, db):
    post_message(client, "FastAPI 的 API 文件在哪裡看", user="UA")  # rank 1 與 rank 2 都有
    chat = db.query(Chat).one()
    assert feedback(client, "UA", chat.chat_id, 1).status_code == 200
    assert sent[-1][1] == "謝謝你的回饋！"
    rows = {r.rank: r.is_helpful for r in db.query(ChatFaq).all()}
    assert rows[1] is True and rows[2] is None
    feedback(client, "UA", chat.chat_id, 0)  # 改變心意
    db.expire_all()
    assert db.query(ChatFaq).filter(ChatFaq.rank == 1).one().is_helpful is False


def test_feedback_from_other_user_rejected(client, sent, db):
    post_message(client, "join", user="UA")
    post_message(client, "api", user="UB")
    chat_a = db.query(Chat).order_by(Chat.chat_id).first()
    feedback(client, "UB", chat_a.chat_id, 1)
    assert "找不到" in sent[-1][1]
    assert db.query(ChatFaq).filter(ChatFaq.is_helpful.isnot(None)).count() == 0


def test_garbage_postback_ignored(client, sent):
    n = len(sent)
    post_event(client, {"type": "postback", "replyToken": "rt", "source": {"userId": "UA"},
                        "postback": {"data": "hello"}})
    assert len(sent) == n


# ---------------- 流量與長度限制 ----------------

def test_rate_limit(client, sent, db, monkeypatch):
    monkeypatch.setenv("RATE_LIMIT_PER_MIN", "2")
    for _ in range(3):
        post_message(client, "join", user="UA")
    assert "有點快" in sent[2][1]
    assert db.query(Chat).count() == 2  # 被擋下的不計入
    post_message(client, "join", user="UB")  # 別人不受影響
    assert "INNER JOIN" in sent[3][1]


def test_too_long_question_rejected(client, sent, db, monkeypatch):
    monkeypatch.setenv("MAX_QUESTION_CHARS", "20")
    post_message(client, "join" * 30)
    assert "太長" in sent[0][1] and db.query(Chat).count() == 0


# ---------------- 統計 ----------------

def test_summary_and_recent(client, sent):
    post_message(client, "join", user="UA")
    post_message(client, "學校餐廳幾點開", user="UA")
    s = client.get("/api/analytics/summary").json()
    assert s["chats"] == 2 and s["answered"] == 1 and s["answer_rate"] == 0.5 and s["members"] == 1
    assert s["faqs"] == 10 and s["ai_enabled"] is False
    recent = client.get("/api/analytics/recent").json()
    assert [r["answered"] for r in recent] == [False, True]  # 新的在前
    assert recent[1]["faq"] == "什麼是 JOIN？" and recent[0]["member_id"] == recent[1]["member_id"]


# ---------------- Gemini 呼叫細節（不連網路，攔截 httpx.post） ----------------

class Captured:
    def __init__(self, status=200, payload=None):
        self.status, self.payload, self.sent = status, payload or {}, []

    def __call__(self, url, headers=None, json=None, timeout=None):
        self.sent.append({"url": url, "headers": headers, "json": json, "timeout": timeout})
        return httpx.Response(self.status, json=self.payload)


def provider():
    return GeminiProvider("SECRET-KEY", "emb-model", "chat-model", 4, 3.0)


@pytest.fixture(autouse=True)
def _clear_embed_style_cache():
    ai._style_cache.clear()


def test_embed_request_and_normalization(monkeypatch):
    cap = Captured(payload={"embeddings": [{"values": [3.0, 4.0, 0.0, 0.0]}]})
    monkeypatch.setattr(httpx, "post", cap)
    vecs = provider().embed(["你好"], "RETRIEVAL_QUERY")
    assert vecs == [[0.6, 0.8, 0.0, 0.0]]  # 長度正規化成 1
    req = cap.sent[0]
    assert req["url"].endswith("/models/emb-model:batchEmbedContents")
    assert req["headers"]["x-goog-api-key"] == "SECRET-KEY" and "SECRET-KEY" not in req["url"]
    item = req["json"]["requests"][0]
    assert item["model"] == "models/emb-model" and item["content"]["parts"][0]["text"] == "你好"
    assert item["taskType"] == "RETRIEVAL_QUERY" and item["outputDimensionality"] == 4
    assert req["timeout"] == 3.0


def test_document_embedding_gets_a_longer_timeout_than_student_questions(monkeypatch):
    cap = Captured(payload={"embeddings": [{"values": [1.0, 0.0, 0.0, 0.0]}]})
    monkeypatch.setattr(httpx, "post", cap)
    provider().embed(["教材段落"], "RETRIEVAL_DOCUMENT")
    provider().embed(["學生的問題"], "RETRIEVAL_QUERY")
    assert [c["timeout"] for c in cap.sent] == [ai.DOC_EMBED_TIMEOUT_SECONDS, 3.0]  # 學生提問仍然是設定的 3 秒（LINE 回覆有時間限制）
    slow = GeminiProvider("k", "m", "c", 4, 120.0)  # 管理者把一般逾時設得更長時，不會被縮短
    slow.embed(["教材段落"], "RETRIEVAL_DOCUMENT")
    assert cap.sent[-1]["timeout"] == 120.0


def test_embed_batches_large_inputs(monkeypatch):
    class Many(Captured):
        def __call__(self, url, headers=None, json=None, timeout=None):
            super().__call__(url, headers, json, timeout)
            return httpx.Response(200, json={"embeddings": [{"values": [1.0]} for _ in json["requests"]]})

    cap = Many()
    monkeypatch.setattr(httpx, "post", cap)
    assert len(provider().embed([f"t{i}" for i in range(120)], "RETRIEVAL_DOCUMENT")) == 120
    assert [len(c["json"]["requests"]) for c in cap.sent] == [50, 50, 20]


def test_http_error_becomes_aierror_without_leaking_key(monkeypatch):
    monkeypatch.setattr(httpx, "post", Captured(status=429, payload={"error": {"message": "quota"}}))
    with pytest.raises(AIError) as e:
        provider().generate("s", "u")
    assert "429" in str(e.value) and "SECRET-KEY" not in str(e.value)


def test_network_error_becomes_aierror(monkeypatch):
    def boom(*a, **k):
        raise httpx.ConnectTimeout("slow")

    monkeypatch.setattr(httpx, "post", boom)
    with pytest.raises(AIError):
        provider().embed(["x"], "RETRIEVAL_QUERY")


def test_generate_parses_text_and_handles_blocked(monkeypatch):
    ok = {"candidates": [{"content": {"parts": [{"text": "你好，"}, {"text": "世界"}]}}]}
    cap = Captured(payload=ok)
    monkeypatch.setattr(httpx, "post", cap)
    assert provider().generate("sys", "usr") == "你好，世界"
    body = cap.sent[0]["json"]
    assert body["systemInstruction"]["parts"][0]["text"] == "sys"
    assert body["contents"][0]["parts"][0]["text"] == "usr"
    assert cap.sent[0]["url"].endswith("/models/chat-model:generateContent")

    monkeypatch.setattr(httpx, "post", Captured(payload={"promptFeedback": {"blockReason": "SAFETY"}}))
    with pytest.raises(AIError, match="SAFETY"):
        provider().generate("s", "u")


def test_embed_wrong_count_is_error(monkeypatch):
    monkeypatch.setattr(httpx, "post", Captured(payload={"embeddings": []}))
    with pytest.raises(AIError):
        provider().embed(["x"], "RETRIEVAL_QUERY")


def test_get_provider_needs_key_and_mode(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    assert ai.get_provider() is None
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    assert ai.get_provider() is not None
    monkeypatch.setenv("SEARCH_MODE", "keyword")
    assert ai.get_provider() is None


def test_embed_truncates_when_google_ignores_dimension(monkeypatch):
    """Google 忽略 outputDimensionality、回傳 8 維時，自己截成 4 維再正規化（實際發生過：要 768 維卻回 3072 維）。"""
    cap = Captured(payload={"embeddings": [{"values": [3.0, 4.0, 0.0, 0.0, 9.0, 9.0, 9.0, 9.0]}]})
    monkeypatch.setattr(httpx, "post", cap)
    assert provider().embed(["x"], "RETRIEVAL_QUERY") == [[0.6, 0.8, 0.0, 0.0]]


def test_embed_tries_other_request_style_when_first_is_rejected(monkeypatch):
    calls = []

    def fake_post(url, headers=None, json=None, timeout=None):
        item = json["requests"][0]
        calls.append("top" if "taskType" in item else "nested" if "embedContentConfig" in item else "none")
        if "taskType" in item:  # 第一種寫法被拒絕
            return httpx.Response(400, json={"error": {"message": "Unknown name taskType"}})
        return httpx.Response(200, json={"embeddings": [{"values": [1.0, 0.0, 0.0, 0.0]}]})

    monkeypatch.setattr(httpx, "post", fake_post)
    assert provider().embed(["x"], "RETRIEVAL_QUERY") == [[1.0, 0.0, 0.0, 0.0]]
    assert calls == ["top", "nested"]
    provider().embed(["y"], "RETRIEVAL_QUERY")
    assert calls == ["top", "nested", "nested"]  # 記住有效的寫法，不再重試


def test_embed_prefers_style_that_gives_right_dimension(monkeypatch):
    calls = []

    def fake_post(url, headers=None, json=None, timeout=None):
        item = json["requests"][0]
        style = "top" if "taskType" in item else "nested" if "embedContentConfig" in item else "none"
        calls.append(style)
        dims = 4 if style == "nested" else 8  # 只有 nested 寫法會被 Google 照辦
        return httpx.Response(200, json={"embeddings": [{"values": [1.0] * dims}]})

    monkeypatch.setattr(httpx, "post", fake_post)
    assert len(provider().embed(["x"], "RETRIEVAL_QUERY")[0]) == 4
    assert calls == ["top", "nested"]


def test_embed_400_on_every_style_raises(monkeypatch):
    monkeypatch.setattr(httpx, "post", Captured(status=400, payload={"error": {"message": "bad"}}))
    with pytest.raises(AIError, match="400"):
        provider().embed(["x"], "RETRIEVAL_QUERY")


# ---------------- 暫時性錯誤自動重試 ----------------
def retry_provider(retries=1):
    return GeminiProvider("SECRET-KEY", "emb-model", "chat-model", 4, 3.0, retries)


OK_TEXT = {"candidates": [{"content": {"parts": [{"text": "好的"}]}}]}


def test_retry_after_503_then_success(monkeypatch):
    from app.services import ai as ai_mod

    calls = []

    def flaky(url, headers=None, json=None, timeout=None):
        calls.append(1)
        if len(calls) == 1:
            return httpx.Response(503, json={"error": {"message": "high demand"}})
        return httpx.Response(200, json=OK_TEXT)

    monkeypatch.setattr(httpx, "post", flaky)
    monkeypatch.setattr(ai_mod.time, "sleep", lambda s: None)
    assert retry_provider().generate("s", "u") == "好的"
    assert len(calls) == 2


def test_retry_after_timeout_then_success(monkeypatch):
    from app.services import ai as ai_mod

    calls = []

    def flaky(url, headers=None, json=None, timeout=None):
        calls.append(1)
        if len(calls) == 1:
            raise httpx.ReadTimeout("slow")
        return httpx.Response(200, json=OK_TEXT)

    monkeypatch.setattr(httpx, "post", flaky)
    monkeypatch.setattr(ai_mod.time, "sleep", lambda s: None)
    assert retry_provider().generate("s", "u") == "好的"
    assert len(calls) == 2


def test_gives_up_after_retries(monkeypatch):
    from app.services import ai as ai_mod

    calls = []

    def always_503(url, headers=None, json=None, timeout=None):
        calls.append(1)
        return httpx.Response(503, json={"error": {"message": "busy"}})

    monkeypatch.setattr(httpx, "post", always_503)
    monkeypatch.setattr(ai_mod.time, "sleep", lambda s: None)
    with pytest.raises(AIError) as e:
        retry_provider(retries=2).generate("s", "u")
    assert "503" in str(e.value) and len(calls) == 3


def test_no_retry_on_client_error(monkeypatch):
    from app.services import ai as ai_mod

    calls = []

    def bad_key(url, headers=None, json=None, timeout=None):
        calls.append(1)
        return httpx.Response(403, json={"error": {"message": "bad key"}})

    monkeypatch.setattr(httpx, "post", bad_key)
    monkeypatch.setattr(ai_mod.time, "sleep", lambda s: None)
    with pytest.raises(AIError):
        retry_provider(retries=3).generate("s", "u")
    assert len(calls) == 1
