"""RAG 的「R」（Retrieval，檢索）：用語意向量找出最像使用者問題的 FAQ。

向量存在 faq.embedding（JSON 陣列）。FAQ 只有幾十～幾百則時，直接在 Python 裡逐一算 cosine 相似度就夠快；
資料量大到幾萬則時，再換成 PostgreSQL 的 pgvector 擴充（只需改這個檔案）。
"""
import logging
import math
from dataclasses import dataclass

from sqlalchemy.orm import Session

from ..models.faq import Faq
from .ai import AIError, GeminiProvider

logger = logging.getLogger("retriever")


@dataclass(frozen=True)
class Hit:
    faq_id: int
    score: float  # cosine 相似度，越大越像


def cosine(a: list[float], b: list[float]) -> float:
    if not a or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def embedding_text(faq: Faq) -> str:
    """拿來算向量的文字：問題 + 答案（答案裡的專有名詞也能幫助找到）。"""
    return f"{faq.question}\n{faq.answer}"[:2000]


def ensure_embeddings(db: Session, provider: GeminiProvider, force: bool = False) -> int:
    """替還沒有向量的 FAQ 補上（force=True 則全部重算）。回傳更新幾則。失敗會丟 AIError。"""
    q = db.query(Faq)
    if not force:
        q = q.filter(Faq.embedding.is_(None))
    faqs = q.order_by(Faq.faq_id).all()
    if not faqs:
        return 0
    vectors = provider.embed([embedding_text(f) for f in faqs], "RETRIEVAL_DOCUMENT")
    for faq, vec in zip(faqs, vectors):
        faq.embedding = vec
    db.commit()
    logger.info("已更新 %d 則 FAQ 的向量", len(faqs))
    return len(faqs)


def search(db: Session, provider: GeminiProvider, text: str, limit: int = 10) -> list[Hit] | None:
    """回傳相似度由高到低的 FAQ；資料庫裡完全沒有向量時回傳 None（呼叫端會退回關鍵字比對）。"""
    rows = db.query(Faq.faq_id, Faq.embedding).filter(Faq.is_active.is_(True), Faq.embedding.isnot(None)).all()
    if not rows:
        return None
    query_vec = provider.embed([text], "RETRIEVAL_QUERY")[0]
    if any(len(vec) != len(query_vec) for _, vec in rows):
        # 換過 embedding 模型或維度設定後，舊向量不能和新向量比較（比出來會是 0 分，看起來像「都找不到」）
        raise AIError("FAQ 的向量維度和目前設定不一致，請到後台 FAQ 管理按「全部重算」")
    hits = [Hit(fid, cosine(query_vec, vec)) for fid, vec in rows]
    hits.sort(key=lambda h: (-h.score, h.faq_id))
    return hits[:limit]


__all__ = ["Hit", "AIError", "cosine", "embedding_text", "ensure_embeddings", "search"]
