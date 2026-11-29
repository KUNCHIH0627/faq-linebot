"""跟 Google Gemini 溝通：把文字變成語意向量（embedding）、請 LLM 根據 FAQ 產生回答。

直接用 httpx 打 REST API（專案本來就有 httpx），不多裝 SDK，少一個相依套件、也少一個版本相容問題。
隱私：只送「問題文字」和「FAQ 內容」給 Google，不送 LINE userId。
API 金鑰放在 HTTP 標頭（x-goog-api-key），不放在網址裡，才不會被記進任何 log。
"""
import logging
import math
import time

import httpx

from ..core import config

logger = logging.getLogger("ai")

BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
BATCH_SIZE = 50

# 設定 taskType / outputDimensionality 的寫法：Google 的新舊文件不一致，實測過其中一種寫法被忽略
# （要 768 維卻回 3072 維）。所以依序嘗試，第一個被接受而且維度正確的就記住，之後都用它。
_EMBED_STYLES = ("top", "nested", "none")
_style_cache: dict[tuple[str, int], str] = {}


# 這些狀態碼代表「Google 暫時忙不過來」，等一下再試通常就會好（其他像 400/401/403 重試也沒用）
RETRYABLE_STATUS = {429, 500, 502, 503, 504}
RETRY_WAIT_SECONDS = 1.0

# 管理者上傳教材時算「教材段落」的向量：沒有學生在等（LINE 的回覆憑證才有時間壓力），一批最多 50 段又比較大，
# 所以逾時比學生提問（AI_TIMEOUT_SECONDS，預設 10 秒）寬鬆
DOC_EMBED_TIMEOUT_SECONDS = 45.0


class AIError(Exception):
    """呼叫外部 AI 失敗（網路、額度、模型名稱錯、被安全機制擋下…）。呼叫端會退回關鍵字比對。"""


def normalize_vector(vec: list[float]) -> list[float]:
    """Google 文件說明：outputDimensionality 小於預設時，向量要自己做長度正規化。"""
    norm = math.sqrt(sum(x * x for x in vec)) or 1.0
    return [x / norm for x in vec]


def fit_dimension(vec: list[float], dim: int) -> list[float]:
    """向量比設定的維度長時，截到前 dim 維再正規化。
    Gemini embedding 的設計允許這樣截短（越前面的維度越重要），所以就算 Google 忽略了維度設定，結果也一致。"""
    return normalize_vector(vec[:dim] if dim and len(vec) > dim else vec)


class GeminiProvider:
    def __init__(self, api_key: str, embed_model: str, chat_model: str, dim: int, timeout: float, retries: int = 0,
                 local_embed: bool = False):
        """local_embed=True：向量改用本機開源模型算（不呼叫 Gemini）；這時 api_key 只用在「產生回答」，可以是空的。"""
        self.local_embed = local_embed
        self.retries = max(0, retries)
        self.api_key = api_key
        self.embed_model = embed_model
        self.chat_model = chat_model
        self.dim = dim
        self.timeout = timeout

    # ---- 共用 ----
    def _post(self, path: str, body: dict, timeout: float | None = None) -> dict:
        """打一次 API；逾時、連線失敗、或 Google 回「忙碌中」(429/5xx) 時，最多再試 self.retries 次。"""
        last: AIError | None = None
        for attempt in range(self.retries + 1):
            if attempt:
                time.sleep(RETRY_WAIT_SECONDS * attempt)
                logger.info("Gemini 重試第 %d 次：%s", attempt, last)
            try:
                resp = httpx.post(
                    f"{BASE_URL}/{path}",
                    headers={"x-goog-api-key": self.api_key, "Content-Type": "application/json"},
                    json=body,
                    timeout=timeout or self.timeout,
                )
            except httpx.HTTPError as e:
                last = AIError(f"連不到 Gemini：{type(e).__name__}")
                last.__cause__ = e
                continue
            if resp.status_code in RETRYABLE_STATUS:
                # 只記狀態碼與 Google 回的錯誤訊息（不含金鑰）
                last = AIError(f"Gemini 回應 {resp.status_code}：{resp.text[:300]}")
                continue
            if resp.status_code != 200:
                raise AIError(f"Gemini 回應 {resp.status_code}：{resp.text[:300]}")
            try:
                return resp.json()
            except ValueError as e:
                raise AIError("Gemini 回傳的不是 JSON") from e
        assert last is not None
        raise last

    # ---- 語意向量 ----
    def _embed_body(self, chunk: list[str], task: str, style: str) -> dict:
        reqs = []
        for t in chunk:
            r = {"model": f"models/{self.embed_model}", "content": {"parts": [{"text": t}]}}
            if style == "top":
                r["taskType"] = task
                r["outputDimensionality"] = self.dim
            elif style == "nested":
                r["embedContentConfig"] = {"taskType": task, "outputDimensionality": self.dim}
            reqs.append(r)
        return {"requests": reqs}

    def embed(self, texts: list[str], task: str) -> list[list[float]]:
        """task：存 FAQ 用 RETRIEVAL_DOCUMENT，查詢問題用 RETRIEVAL_QUERY（兩者搭配檢索效果最好）。"""
        if self.local_embed:
            from . import localembed

            try:
                return localembed.get_embedder().embed(texts, task)
            except localembed.LocalEmbedError as e:
                raise AIError(f"本機 embedding 不能用：{e}") from e
        if not self.api_key:
            raise AIError("沒有設定 GEMINI_API_KEY，無法呼叫 Gemini embedding")
        out: list[list[float]] = []
        path = f"models/{self.embed_model}:batchEmbedContents"
        cache_key = (self.embed_model, self.dim)
        timeout = max(self.timeout, DOC_EMBED_TIMEOUT_SECONDS) if task == "RETRIEVAL_DOCUMENT" else self.timeout
        for i in range(0, len(texts), BATCH_SIZE):
            chunk = texts[i : i + BATCH_SIZE]
            styles = [_style_cache[cache_key]] if cache_key in _style_cache else list(_EMBED_STYLES)
            last_error: AIError | None = None
            for style in styles:
                try:
                    data = self._post(path, self._embed_body(chunk, task, style), timeout)
                except AIError as e:
                    last_error = e
                    if "回應 400" in str(e):  # 這種寫法被拒絕，換下一種
                        continue
                    raise
                embs = data.get("embeddings") or []
                if len(embs) != len(chunk) or any(not e.get("values") for e in embs):
                    raise AIError("Gemini 回傳的向量數量不對")
                if len(embs[0]["values"]) > self.dim and style != styles[-1]:
                    last_error = AIError(f"寫法 {style} 沒有生效（回傳 {len(embs[0]['values'])} 維）")
                    continue  # 維度沒照設定，換下一種寫法試試
                _style_cache[cache_key] = style
                out.extend(fit_dimension(e["values"], self.dim) for e in embs)
                break
            else:
                raise last_error or AIError("Gemini embedding 失敗")
        return out

    # ---- 產生回答 ----
    def generate(self, system: str, user: str) -> str:
        if not self.api_key:
            raise AIError("沒有設定 GEMINI_API_KEY，無法產生回答")
        body = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": user}]}],
            "generationConfig": {"temperature": 0.2, "maxOutputTokens": 1500},
        }
        data = self._post(f"models/{self.chat_model}:generateContent", body)
        cands = data.get("candidates") or []
        if not cands:
            reason = (data.get("promptFeedback") or {}).get("blockReason", "沒有候選回答")
            raise AIError(f"Gemini 沒有產生回答：{reason}")
        parts = (cands[0].get("content") or {}).get("parts") or []
        text = "".join(p.get("text", "") for p in parts).strip()
        if not text:
            raise AIError(f"Gemini 回答是空的（finishReason={cands[0].get('finishReason')}）")
        return text


def get_provider() -> GeminiProvider | None:
    """沒有任何可用的 AI（沒金鑰、也沒設本機 embedding）或 SEARCH_MODE=keyword 時回傳 None，系統自動只用關鍵字比對。
    EMBEDDING_PROVIDER=local：向量用本機開源模型算，Gemini（要有金鑰）只負責最後整理答案；
    沒有金鑰時檢索照常，回答改成教材原文摘錄。"""
    if config.search_mode() == "keyword":
        return None
    key = config.gemini_api_key()
    local = config.embedding_provider() == "local"
    if not key and not local:
        return None
    embed_model = config.embed_model_label() if local else config.gemini_embed_model()
    return GeminiProvider(
        key, embed_model, config.gemini_chat_model(), config.embed_dim(), config.ai_timeout(),
        config.ai_retries(), local_embed=local,
    )
