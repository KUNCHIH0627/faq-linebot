"""跟 LINE 溝通的兩件事：驗證簽章、回覆訊息。"""
import base64
import hashlib
import hmac
import logging
import os

import httpx

logger = logging.getLogger("line")

REPLY_URL = "https://api.line.me/v2/bot/message/reply"
LOADING_URL = "https://api.line.me/v2/bot/chat/loading/start"


def get_secret() -> str:
    return os.getenv("LINE_CHANNEL_SECRET", "")


def get_token() -> str:
    return os.getenv("LINE_CHANNEL_ACCESS_TOKEN", "")


def verify_signature(body: bytes, signature: str | None) -> bool:
    """LINE 會用 Channel Secret 對「原始 body」做 HMAC-SHA256 再 base64，放在 X-Line-Signature。
    我們自己算一次，一樣才代表請求真的來自 LINE。"""
    secret = get_secret()
    if not secret or not signature:
        return False
    digest = hmac.new(secret.encode(), body, hashlib.sha256).digest()
    expected = base64.b64encode(digest).decode()
    return hmac.compare_digest(expected, signature)


def feedback_buttons(chat_id: int) -> dict:
    """回覆底下的「有幫助／沒幫助」快速按鈕（Quick Reply）。按下去會送出 postback，不會在聊天室多出一則訊息。"""
    def item(label: str, value: int) -> dict:
        return {"type": "action", "action": {"type": "postback", "label": label, "data": f"fb:{chat_id}:{value}"}}

    return {"items": [item("👍 有幫助", 1), item("👎 沒幫助", 0)]}


async def reply_text(reply_token: str, text: str, chat_id: int | None = None) -> None:
    """用 replyToken 回覆一則文字（LINE 單則文字上限 5000 字）。失敗只記錄，不讓 webhook 掛掉。
    給了 chat_id 就附上「有幫助／沒幫助」按鈕。"""
    token = get_token()
    if not token:
        logger.error("沒有設定 LINE_CHANNEL_ACCESS_TOKEN，無法回覆")
        return
    message: dict = {"type": "text", "text": text[:5000]}
    if chat_id is not None:
        message["quickReply"] = feedback_buttons(chat_id)
    payload = {"replyToken": reply_token, "messages": [message]}
    try:
        async with httpx.AsyncClient(timeout=10) as client:
            resp = await client.post(
                REPLY_URL, json=payload, headers={"Authorization": f"Bearer {token}"}
            )
        if resp.status_code != 200:
            logger.error("LINE 回覆失敗 %s: %s", resp.status_code, resp.text)
    except httpx.HTTPError as e:
        logger.error("LINE 回覆發生網路錯誤: %s", e)


async def show_loading(user_id: str | None, seconds: int) -> None:
    """在 LINE 1 對 1 聊天室顯示「對方輸入中…」的載入動畫（三個點），讓學生知道機器人正在處理。
    LINE 規定秒數是 5 的倍數、5～60；動畫會在機器人下一次回覆時自動消失。
    這只是加分功能：沒設定、秒數是 0、失敗或逾時都只記錄，絕不影響後面的回答。"""
    if not user_id or seconds <= 0:
        return
    token = get_token()
    if not token:
        return
    seconds = min(60, max(5, round(seconds / 5) * 5))
    try:
        async with httpx.AsyncClient(timeout=3) as client:
            resp = await client.post(
                LOADING_URL,
                json={"chatId": user_id, "loadingSeconds": seconds},
                headers={"Authorization": f"Bearer {token}"},
            )
        if resp.status_code >= 300:
            logger.warning("LINE 載入動畫失敗 %s: %s", resp.status_code, resp.text)
    except httpx.HTTPError as e:
        logger.warning("LINE 載入動畫發生網路錯誤: %s", e)
