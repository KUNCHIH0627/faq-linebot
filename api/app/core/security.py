"""管理端（FAQ 增刪改、統計、後台頁面）的簡單驗證：一組 ADMIN_TOKEN。

呼叫方式：HTTP 標頭 Authorization: Bearer <ADMIN_TOKEN>。
Swagger（/api/docs）右上角 Authorize 按鈕貼上 token 就能測。
沒設定 ADMIN_TOKEN 時一律拒絕（503），而不是放行：
  放在 Cloudflare Tunnel / 反向代理後面時，所有請求看起來都是「本機」，不能用來源 IP 判斷。
"""
import hmac

from fastapi import Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from . import config

_bearer = HTTPBearer(auto_error=False, description="填 .env 裡的 ADMIN_TOKEN")


def require_admin(creds: HTTPAuthorizationCredentials | None = Depends(_bearer)) -> None:
    token = config.admin_token()
    if not token:
        raise HTTPException(status_code=503, detail="伺服器尚未設定 ADMIN_TOKEN，管理功能停用")
    if creds is None or not hmac.compare_digest(creds.credentials.encode(), token.encode()):
        raise HTTPException(
            status_code=401, detail="需要有效的管理 token", headers={"WWW-Authenticate": "Bearer"}
        )
