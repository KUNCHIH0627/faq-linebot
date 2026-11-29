"""向量庫：段落的語意向量怎麼存、怎麼找最相似的。有兩種引擎，對外介面一樣：

  pgvector  PostgreSQL 的向量擴充。chunk 多一個 embedding_vec vector(維度) 欄位和 HNSW 索引，
            用 <=>（cosine 距離）排序，相似度 = 1 - 距離。資料多的時候由資料庫負責找，不用把向量全讀進 Python。
  python    向量存成 JSON，在 Python 裡逐一算 cosine。沒有 pgvector（或用 SQLite）時用這個，資料量幾千段內都夠快。

兩種引擎算出來的分數是同一個意思（cosine 相似度），所以門檻設定不用跟著換。
chunk.embedding（JSON）一律會寫入，是「正本」；embedding_vec 是給 pgvector 搜尋用的副本，
隨時可以用 sync() 從正本重建。
"""
import logging
import threading

from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from ..core import config
from ..models.knowledge import Chunk
from .ai import AIError
from .retriever import cosine  # 沿用 FAQ 檢索那份，兩邊算法一致

logger = logging.getLogger("vectorstore")

INDEX_NAME = "idx_chunk_embedding_vec"


class VectorStoreError(AIError):
    """向量庫本身出問題（維度對不上、pgvector 查詢失敗）。繼承 AIError：呼叫端處理方式一樣，退回備用的關鍵字比對。"""


_lock = threading.Lock()
# ready：pgvector 欄位已經就緒。reason：沒就緒的原因（顯示在後台）。index：有沒有成功建立 HNSW 索引
_state: dict = {"ready": False, "reason": "尚未檢查", "index": False, "dim": None}


# ───────────────────────── 引擎判斷 ─────────────────────────


def backend() -> str:
    """目前實際使用的引擎："pgvector" 或 "python"。"""
    if config.vector_backend() == "python" or not _state["ready"]:
        return "python"
    return "pgvector"


def info() -> dict:
    """給 /health 與後台顯示：用哪個引擎、為什麼。"""
    b = backend()
    return {
        "backend": b,
        "reason": "" if b == "pgvector" else _state["reason"],
        "index": "hnsw" if b == "pgvector" and _state["index"] else None,
        "dim": _state["dim"] if b == "pgvector" else None,
    }


def ensure_schema(bind) -> dict:
    """（啟動時、建資料表後呼叫）決定向量引擎；用 pgvector 時順便建好欄位與索引。可以重複呼叫。

    VECTOR_BACKEND=auto：能用就用 pgvector，不能用就安靜地退回 Python（原因記在 info()['reason']）。
    VECTOR_BACKEND=pgvector：不能用就丟 RuntimeError，不偷偷退回。
    """
    mode = config.vector_backend()
    with _lock:
        _state.update(ready=False, index=False, dim=None)
        if mode == "python":
            _state["reason"] = "設定為 VECTOR_BACKEND=python"
            return info()
        if bind.dialect.name != "postgresql":
            _state["reason"] = "資料庫不是 PostgreSQL（目前是 %s）" % bind.dialect.name
            if mode == "pgvector":
                raise RuntimeError("VECTOR_BACKEND=pgvector 需要 PostgreSQL，但 DATABASE_URL 指到 " + bind.dialect.name)
            return info()
        try:
            _setup_pgvector(bind)
        except Exception as e:  # noqa: BLE001  無論什麼原因都不能讓伺服器開不起來（除非使用者明確要求 pgvector）
            _state.update(ready=False, reason=_short(e))
            logger.warning("pgvector 不可用，改用 Python 計算相似度：%s", _state["reason"])
            if mode == "pgvector":
                raise RuntimeError(
                    "VECTOR_BACKEND=pgvector，但 pgvector 無法使用：" + _state["reason"]
                    + "。請用 postgres 超級使用者在這個資料庫執行一次：CREATE EXTENSION vector;"
                ) from e
        return info()


def _short(e: Exception) -> str:
    msg = str(getattr(e, "orig", None) or e).strip().splitlines()
    return (msg[0] if msg else type(e).__name__)[:200]


def _setup_pgvector(bind) -> None:
    dim = config.embed_dim()
    with bind.connect() as conn:
        conn = conn.execution_options(isolation_level="AUTOCOMMIT")
        if not conn.execute(text("SELECT 1 FROM pg_extension WHERE extname = 'vector'")).first():
            # 只有超級使用者能建立擴充；沒權限會在這裡丟錯，由 ensure_schema 轉成「不可用」
            conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        existing = conn.execute(
            text(
                "SELECT format_type(a.atttypid, a.atttypmod) FROM pg_attribute a "
                "WHERE a.attrelid = to_regclass('chunk') AND a.attname = 'embedding_vec' AND NOT a.attisdropped"
            )
        ).scalar()
        if existing and existing != f"vector({dim})":
            # EMBED_DIM 改過：舊副本維度不對、沒有用了。丟掉重建，之後從正本（JSON）同步
            logger.warning("embedding_vec 目前是 %s，EMBED_DIM 是 %d，重建欄位", existing, dim)
            conn.execute(text("ALTER TABLE chunk DROP COLUMN embedding_vec"))
            existing = None
        if not existing:
            conn.execute(text(f"ALTER TABLE chunk ADD COLUMN embedding_vec vector({dim})"))
        index = True
        try:
            conn.execute(
                text(f"CREATE INDEX IF NOT EXISTS {INDEX_NAME} ON chunk USING hnsw (embedding_vec vector_cosine_ops)")
            )
        except SQLAlchemyError as e:  # pgvector 0.5.0 以前沒有 HNSW；沒索引只是慢一點，結果一樣準
            index = False
            logger.warning("沒有建立 HNSW 索引（pgvector 版本太舊？），仍可搜尋：%s", _short(e))
    _state.update(ready=True, reason="", index=index, dim=dim)


# ───────────────────────── 寫入 ─────────────────────────


def _literal(vec: list[float]) -> str:
    """pgvector 的文字格式：[0.1,0.2,...]"""
    return "[" + ",".join(format(float(x), ".8g") for x in vec) + "]"


def store_embeddings(db: Session, pairs: list[tuple[int, list[float]]], model: str | None = None) -> None:
    """把 (chunk_id, 向量) 寫進資料庫並 commit。正本（JSON）一定寫；用 pgvector 時副本一起寫。"""
    if not pairs:
        return
    for chunk_id, vec in pairs:
        db.query(Chunk).filter(Chunk.chunk_id == chunk_id).update(
            {"embedding": list(vec), "embedding_model": model}, synchronize_session=False
        )
    if backend() == "pgvector":
        try:
            db.execute(
                text("UPDATE chunk SET embedding_vec = CAST(:v AS vector) WHERE chunk_id = :id"),
                [{"v": _literal(vec), "id": cid} for cid, vec in pairs],
            )
        except SQLAlchemyError as e:
            db.rollback()
            raise VectorStoreError(f"寫入 pgvector 失敗：{_short(e)}（EMBED_DIM 和 embedding_vec 的維度一致嗎？）") from e
    db.commit()


def clear_embeddings(db: Session, document_id: int | None = None) -> None:
    """清掉向量（要重算之前用）。document_id 省略 = 全部。"""
    q = db.query(Chunk)
    if document_id is not None:
        q = q.filter(Chunk.document_id == document_id)
    q.update({"embedding": None, "embedding_model": None}, synchronize_session=False)
    if backend() == "pgvector":
        if document_id is None:
            db.execute(text("UPDATE chunk SET embedding_vec = NULL"))
        else:
            db.execute(text("UPDATE chunk SET embedding_vec = NULL WHERE document_id = :d"), {"d": document_id})
    db.commit()


def sync(db: Session) -> int:
    """用正本（JSON）補齊 pgvector 副本。回傳補了幾段。
    用在：後來才裝 pgvector、或欄位被重建過。Python 引擎不需要做任何事。"""
    if backend() != "pgvector":
        return 0
    dim = _state["dim"]
    res = db.execute(
        text(
            "UPDATE chunk SET embedding_vec = CAST(CAST(embedding AS text) AS vector) "
            "WHERE embedding_vec IS NULL AND embedding IS NOT NULL AND json_array_length(embedding) = :dim"
        ),
        {"dim": dim},
    )
    db.commit()
    return res.rowcount or 0


# ───────────────────────── 搜尋 ─────────────────────────


def nearest(db: Session, query_vec: list[float], limit: int) -> list[tuple[int, float]]:
    """最相似的 limit 個啟用中段落：[(chunk_id, cosine 相似度), ...]，由高到低。沒有任何向量時回傳空清單。"""
    if backend() == "pgvector":
        q = _literal(query_vec)
        try:
            rows = db.execute(
                text(
                    "SELECT chunk_id, 1 - (embedding_vec <=> CAST(:q AS vector)) AS score FROM chunk "
                    "WHERE is_active AND embedding_vec IS NOT NULL "
                    "ORDER BY embedding_vec <=> CAST(:q AS vector), chunk_id LIMIT :k"
                ),
                {"q": q, "k": limit},
            ).all()
        except SQLAlchemyError as e:
            db.rollback()
            raise VectorStoreError(
                f"pgvector 查詢失敗：{_short(e)}（EMBED_DIM 改過的話，請重新計算向量）"
            ) from e
        return [(r[0], float(r[1])) for r in rows]

    rows = db.query(Chunk.chunk_id, Chunk.embedding).filter(
        Chunk.is_active.is_(True), Chunk.embedding.isnot(None)
    ).all()
    if any(len(vec) != len(query_vec) for _, vec in rows):
        # 換過 embedding 模型或維度設定後，舊向量不能和新向量比較（比出來會是 0 分，看起來像「都找不到」）
        raise VectorStoreError("教材段落的向量維度和目前設定不一致，請到「知識庫」頁面重新計算向量")
    scored = [(cid, cosine(query_vec, vec)) for cid, vec in rows]
    scored.sort(key=lambda x: (-x[1], x[0]))
    return scored[:limit]


def count_embedded(db: Session) -> int:
    return db.query(Chunk.chunk_id).filter(Chunk.is_active.is_(True), Chunk.embedding.isnot(None)).count()
