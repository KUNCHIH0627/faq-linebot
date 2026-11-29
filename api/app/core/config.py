"""所有可以用 .env 調整的設定都集中在這裡。

每次呼叫才讀環境變數（而不是 import 時讀一次），所以測試或改完 .env 重啟後設定都會即時生效。
"""
import os


def _float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except ValueError:
        return default


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except ValueError:
        return default


def search_mode() -> str:
    """auto：有 GEMINI_API_KEY 就用 RAG，沒有或失敗就退回關鍵字；
    rag：同 auto（保留給之後想強制時用）；keyword：只用關鍵字，不呼叫任何外部 AI。"""
    mode = os.getenv("SEARCH_MODE", "auto").strip().lower()
    return mode if mode in {"auto", "rag", "keyword"} else "auto"


def gemini_api_key() -> str:
    return os.getenv("GEMINI_API_KEY", "").strip()


def gemini_embed_model() -> str:
    return os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-001").strip()


def gemini_chat_model() -> str:
    # 模型名稱 Google 會更新，壞掉時到 Google AI Studio 查最新名稱，改 .env 即可，不用改程式
    return os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite").strip()


def embedding_provider() -> str:
    """向量由誰產生：gemini（呼叫 Google）或 local（本機開源模型，用 ONNX 跑，不連網）。"""
    v = os.getenv("EMBEDDING_PROVIDER", "gemini").strip().lower()
    return v if v in {"gemini", "local"} else "gemini"


def embed_dim() -> int:
    if embedding_provider() == "local":
        return local_embed_dim()
    return _int("EMBED_DIM", 768)


def embed_model_label() -> str:
    """畫面上顯示、也記在資料庫 embedding_model 欄位的名稱。"""
    if embedding_provider() == "local":
        return f"local:{local_embed_dir().name}"
    return gemini_embed_model()


# ---- 本機 embedding（EMBEDDING_PROVIDER=local 時才用到）----
def local_embed_dir():
    """模型資料夾。相對路徑是相對於 api 資料夾（.env 所在的地方）。"""
    from pathlib import Path

    p = Path(os.getenv("LOCAL_EMBED_MODEL_DIR", "models/multilingual-e5-small").strip())
    return p if p.is_absolute() else Path(__file__).resolve().parents[2] / p


def local_embed_file() -> str:
    """指定 .onnx 檔名；留空 = 自動找（優先 model_quantized.onnx，其次 model.onnx）。"""
    return os.getenv("LOCAL_EMBED_ONNX_FILE", "").strip()


def local_embed_dim() -> int:
    return _int("LOCAL_EMBED_DIM", 384)


def local_embed_query_prefix() -> str:
    """e5 系列模型要求：問題前面加 "query: "、教材段落前面加 "passage: "。換成沒有這個規定的模型時設成空白。"""
    return os.getenv("LOCAL_EMBED_QUERY_PREFIX", "query: ")


def local_embed_doc_prefix() -> str:
    return os.getenv("LOCAL_EMBED_DOC_PREFIX", "passage: ")


def local_embed_max_len() -> int:
    return max(16, _int("LOCAL_EMBED_MAX_LEN", 512))


def local_embed_threads() -> int:
    """算向量用幾個執行緒。VM 記憶體與 CPU 都小時用 1～2。"""
    return max(1, _int("LOCAL_EMBED_THREADS", 2))


def rag_top_k() -> int:
    return max(1, _int("RAG_TOP_K", 3))


def rag_threshold() -> float:
    """相似度（cosine，-1～1）達到這個值才算「找到答案」。要用對照頁實測後微調。"""
    return _float("RAG_THRESHOLD", 0.67)


def rag_suggest_threshold() -> float:
    """沒達門檻但超過這個值，會列成「你是不是想問」。"""
    return _float("RAG_SUGGEST_THRESHOLD", 0.60)


def ai_timeout() -> float:
    """呼叫 Gemini 最多等幾秒。LINE 的 replyToken 很快會過期，等太久整則回覆就送不出去。"""
    return _float("AI_TIMEOUT_SECONDS", 10.0)


def ai_retries() -> int:
    """Gemini 逾時或回「忙碌中」(429/5xx) 時，最多自動重試幾次。0 = 不重試。"""
    return max(0, min(_int("AI_RETRIES", 1), 3))


def rate_limit_per_min() -> int:
    """每位使用者每分鐘最多幾則（保護 LLM 費用）。0 = 不限制。"""
    return _int("RATE_LIMIT_PER_MIN", 10)


def max_question_chars() -> int:
    return _int("MAX_QUESTION_CHARS", 500)


def admin_token() -> str:
    return os.getenv("ADMIN_TOKEN", "").strip()


def keyword_rescue() -> bool:
    """RAG 沒找到答案時，如果關鍵字比對有明確命中，就用關鍵字的結果（備援）。"""
    return os.getenv("KEYWORD_RESCUE", "true").strip().lower() not in {"0", "false", "no", "off"}


# ---------------- 教材知識庫（上傳 md → 切段 → 向量 → 檢索） ----------------

def knowledge_mode() -> str:
    """機器人用什麼當知識來源。
    auto（預設）：有上傳教材（至少一個啟用中的段落）就只根據教材回答，沒有就用舊的 FAQ；
    documents：永遠用教材（還沒上傳就回「教材還沒準備好」）；faq：永遠用舊的 FAQ（對照或除錯用）。"""
    mode = os.getenv("KNOWLEDGE_MODE", "auto").strip().lower()
    return mode if mode in {"auto", "documents", "faq"} else "auto"


def vector_backend() -> str:
    """向量放哪裡比。auto（預設）：PostgreSQL 有裝 pgvector 就用它，否則退回 Python 計算；
    pgvector：一定要用 pgvector（沒裝會在啟動時報錯，不偷偷退回）；python：永遠在 Python 裡算 cosine。"""
    mode = os.getenv("VECTOR_BACKEND", "auto").strip().lower()
    return mode if mode in {"auto", "pgvector", "python"} else "auto"


def chunk_candidates() -> int:
    """先從向量庫撈出最相似的幾段當候選（會全部記進 chat_chunk，之後算 Recall@10 用）。"""
    return max(1, _int("CHUNK_CANDIDATES", 10))


def chunk_top_k() -> int:
    """候選裡面，過了門檻的前幾段交給 LLM。"""
    return max(1, _int("CHUNK_TOP_K", 3))


def chunk_threshold() -> float:
    """段落相似度（cosine）達到這個值才算「教材裡有答案」。
    ⚠️ 預設值只是起點：要用你自己的測試題量過之後再調（python -m app.eval_retrieval）。"""
    return _float("CHUNK_THRESHOLD", 0.60)


def chunk_suggest_threshold() -> float:
    """沒達門檻但超過這個值，會列成「相近的章節」。"""
    return _float("CHUNK_SUGGEST_THRESHOLD", 0.52)


def lexical_threshold() -> float:
    """備用的「關鍵字比對」要多像才算找到（0～1）。只有向量檢索不能用時才會走到。"""
    return _float("LEXICAL_THRESHOLD", 0.5)


def max_upload_bytes() -> int:
    return max(1024, _int("MAX_UPLOAD_BYTES", 2 * 1024 * 1024))


def chunk_max_chars() -> int:
    return _int("CHUNK_MAX_CHARS", 800)


def chunk_overlap_chars() -> int:
    return _int("CHUNK_OVERLAP_CHARS", 200)


def chunk_min_chars() -> int:
    return _int("CHUNK_MIN_CHARS", 200)


# ---------------- 公開首頁 ----------------

def site_title() -> str:
    return os.getenv("SITE_TITLE", "課程 FAQ 小幫手").strip() or "課程 FAQ 小幫手"


def site_samples() -> list[str]:
    """首頁「網頁試問」旁邊的範例問題（點一下就送出）。用 | 隔開，最多 6 個、每個最多 60 字。
    沒設定時：FAQ 模式用內建的範例；教材模式不顯示範例（範例要換成「你上傳的教材答得出來」的問題才有意義）。"""
    return [x.strip()[:60] for x in os.getenv("SITE_SAMPLES", "").split("|") if x.strip()][:6]


def line_add_friend_url() -> str:
    """LINE 官方帳號的加好友連結（Official Account Manager → 增加好友 → 取得網址，像 https://lin.ee/xxxx）。
    只接受 https 開頭；沒設定就不顯示 QR code。"""
    url = os.getenv("LINE_ADD_FRIEND_URL", "").strip()
    return url if url.startswith("https://") else ""


def line_loading_seconds() -> int:
    """學生在 LINE 1 對 1 傳訊息後，顯示「輸入中…」動畫最久幾秒（5～60，5 的倍數）。0 = 關閉。"""
    n = _int("LINE_LOADING_SECONDS", 30)
    return 0 if n <= 0 else min(60, max(5, n))


def public_ask_enabled() -> bool:
    return os.getenv("PUBLIC_ASK_ENABLED", "true").strip().lower() not in {"0", "false", "no", "off"}


def public_ask_per_min() -> int:
    """首頁「網頁版試問」每個 IP 每分鐘最多幾次（會呼叫 Gemini，所以要限制）。"""
    return _int("PUBLIC_ASK_PER_MIN", 5)


def public_ask_per_day() -> int:
    """首頁「網頁版試問」全站每天最多幾次，用完當天就暫停，保護 Gemini 額度。0 = 不限制。"""
    return _int("PUBLIC_ASK_PER_DAY", 200)


def trust_proxy_headers() -> bool:
    """在反向代理 / Cloudflare 後面時，真正的使用者 IP 在 X-Forwarded-For 或 CF-Connecting-IP。"""
    return os.getenv("TRUST_PROXY_HEADERS", "true").strip().lower() not in {"0", "false", "no", "off"}
