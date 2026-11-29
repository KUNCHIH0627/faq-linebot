"""簡單的流量限制：同一位使用者 1 分鐘內最多 N 則，避免有人狂刷把 LLM 額度用光。

存在記憶體裡（單一行程夠用）；如果之後用多個 worker 部署，要改存到 Redis 或資料庫。
"""
import time
from collections import defaultdict, deque

from ..core import config

_events: dict[str, deque] = defaultdict(deque)


def allow(key: str | None, limit: int | None = None, window: float = 60.0) -> bool:
    """key 在最近 window 秒內是否還沒超過 limit 次。沒給 limit 就用「每位使用者每分鐘」的設定。
    回傳 True 代表放行（並記一次）。limit <= 0 或沒有 key 代表不限制。"""
    if limit is None:
        limit = config.rate_limit_per_min()
    if limit <= 0 or not key:
        return True
    now = time.monotonic()
    q = _events[key]
    while q and now - q[0] > window:
        q.popleft()
    if len(q) >= limit:
        return False
    q.append(now)
    return True


def reset() -> None:
    _events.clear()
