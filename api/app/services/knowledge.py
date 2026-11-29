"""教材知識庫的檢索（RAG 的 R）：算向量、找最相似的段落，以及向量不能用時的備用關鍵字比對。

流程：
  上傳 md → ingest.save_document 切段入庫 → embed_chunks 算向量（RETRIEVAL_DOCUMENT）
  提問 → search：問題轉向量（RETRIEVAL_QUERY）→ vectorstore.nearest 找最相似的 N 段（pgvector 或 Python）
"""
import logging
import time
import math
import re
import unicodedata
from dataclasses import dataclass

from sqlalchemy import case, func
from sqlalchemy.orm import Session

from ..models.knowledge import Chunk
from . import vectorstore
from .ai import AIError

logger = logging.getLogger("knowledge")

EMBED_INPUT_MAX = 3000


@dataclass(frozen=True)
class ChunkHit:
    chunk_id: int
    score: float  # 向量檢索：cosine 相似度；備用比對：0～1 的涵蓋率


# ───────────────────────── 文字與出處 ─────────────────────────


# 表格分隔線 |---|---|、分隔橫線、ASCII 框線圖。刻意不處理 ===（JavaScript 的嚴格相等，問題裡可能真的會問到）
_DECORATION = re.compile(r"-{3,}|={5,}|_{3,}|[─-╿]+")
_SPACES = re.compile(r"[ \t]{2,}")


def strip_decoration(text: str) -> str:
    """去掉沒有語意的裝飾符號（表格分隔線、一長串橫線、框線）。
    它們只會稀釋向量，而且白白多花 token。只用在「算向量」的輸入，存起來、給 LLM 看的原文一個字都不動。"""
    return _SPACES.sub(" ", _DECORATION.sub(" ", text))


def embedding_input(heading_path: list[str] | tuple[str, ...], text: str) -> str:
    """拿去算向量的文字：標題路徑 + 內容（去掉裝飾符號）。格式和 chunker.Chunk.embedding_text 相同。"""
    head = " › ".join(heading_path or [])
    body = strip_decoration(text)
    return (f"{head}\n{body}" if head else body)[:EMBED_INPUT_MAX]


def label(chunk: Chunk, depth: int = 3) -> str:
    """段落的簡短名稱：標題路徑的最後幾層。沒有標題（第一個標題之前的內容）就用檔名。"""
    path = list(chunk.heading_path or [])
    if path:
        return " › ".join(path[-depth:])
    return chunk.document.filename if chunk.document else "（未命名）"


def source_line(chunk: Chunk) -> str:
    """回覆最後面的出處行。"""
    doc = chunk.document
    who = f"【{doc.course.name}】" if doc and doc.course else (f"《{doc.filename}》" if doc else "")
    return f"📖 出處：{who}{label(chunk)}"


def has_active_chunks(db: Session) -> bool:
    return db.query(Chunk.chunk_id).filter(Chunk.is_active.is_(True)).first() is not None


def has_embeddings(db: Session) -> bool:
    return vectorstore.count_embedded(db) > 0


# ───────────────────────── 算向量 ─────────────────────────


def embed_chunks(
    db: Session,
    provider,
    *,
    document_id: int | None = None,
    limit: int | None = None,
) -> tuple[int, int]:
    """替還沒有向量的段落補上向量（全部，或只有某份文件）。回傳 (這次算了幾段, 還剩幾段沒算)。

    limit：這次最多算幾段。網頁上傳後分批呼叫，每批回傳還剩多少，畫面就能顯示進度條；
    中途失敗（AIError）時已經算完的批次已經存好，再按一次會從沒算的接著算。"""
    q = db.query(Chunk).filter(Chunk.embedding.is_(None))
    if document_id is not None:
        q = q.filter(Chunk.document_id == document_id)
    total = q.count()
    if total == 0:
        return 0, 0
    rows = q.order_by(Chunk.chunk_id).limit(limit).all() if limit else q.order_by(Chunk.chunk_id).all()
    vectors = provider.embed([embedding_input(c.heading_path, c.text) for c in rows], "RETRIEVAL_DOCUMENT")
    if len(vectors) != len(rows):
        raise AIError("Gemini 回傳的向量數量不對")
    model = getattr(provider, "embed_model", None)
    vectorstore.store_embeddings(db, [(c.chunk_id, v) for c, v in zip(rows, vectors)], model)
    logger.info("已替 %d 段教材計算向量", len(rows))
    return len(rows), total - len(rows)


def reset_embeddings(db: Session, document_id: int | None = None) -> None:
    """清掉向量，之後用 embed_chunks 重新計算（換了 embedding 模型或維度時用）。"""
    vectorstore.clear_embeddings(db, document_id)


# ───────────────────────── 檢索 ─────────────────────────


def search(db: Session, provider, text: str, limit: int = 10) -> list[ChunkHit] | None:
    """向量檢索：回傳最相似的 limit 段（由高到低）。完全沒有向量時回傳 None（呼叫端改用備用比對）。
    失敗會丟 AIError（Gemini 不可用、向量維度不一致…）。"""
    if not has_embeddings(db):
        return None
    t0 = time.perf_counter()
    query_vec = provider.embed([text], "RETRIEVAL_QUERY")[0]
    t1 = time.perf_counter()
    hits = [ChunkHit(cid, score) for cid, score in vectorstore.nearest(db, query_vec, limit)]
    logger.info("計時｜問題向量化 %.1f 秒、資料庫相似度搜尋 %.1f 秒", t1 - t0, time.perf_counter() - t1)
    return hits


def rerank(text: str, hits: list[ChunkHit]) -> list[ChunkHit]:
    """重排的預留空位（目前不做事，原樣回傳）。

    以後想加 cross-encoder 或 LLM 重排，只要改這個函式：輸入是向量檢索的前 N 名候選，輸出是重排後的順序。
    要不要加，用測試題比較「前 10 名有正確段落、但前 3 名沒有」的題數再決定（見 README 的評估方法）。"""
    return hits


# ───────────────────────── 備用：關鍵字比對 ─────────────────────────
# 向量檢索不能用時（沒設 GEMINI_API_KEY、Gemini 當機、段落還沒算向量）的備案。
# 不呼叫任何外部服務：把問題和段落都切成詞，看問題裡的詞有多少出現在段落裡，越少見的詞（idf）權重越大。

_CJK_RUN = re.compile(r"[\u3040-\u30ff\u3400-\u9fff]+")
_ASCII_WORD = re.compile(r"[a-z0-9]+")
# 問句裡幾乎每題都有、沒有檢索價值的詞，先從中文句子裡拿掉
_QUESTION_WORDS = re.compile(
    "|".join(
        sorted(
            ["為什麼", "是什麼", "什麼", "怎麼", "如何", "請問", "哪些", "哪個", "可以", "是否", "一下", "有沒有", "能不能"],
            key=len,
            reverse=True,
        )
    )
)
# 虛字：句子在這裡斷開，避免「境要」「裝嗎」這種跨詞的垃圾組合
_FUNCTION_CHARS = re.compile("[的了是要我你有在和跟與及或嗎呢吧啊都也就會能可該把被讓對於]")


def tokens(text: str) -> set[str]:
    """英數字取整個字（至少 2 個字元），中文取相鄰兩字（bigram）。問題和段落用同一套切法，所以比得起來。"""
    t = unicodedata.normalize("NFKC", text).lower()
    out = {w for w in _ASCII_WORD.findall(t) if len(w) >= 2}
    cleaned = _FUNCTION_CHARS.sub(" ", _QUESTION_WORDS.sub(" ", t))
    for run in _CJK_RUN.findall(cleaned):
        out.update(run[i : i + 2] for i in range(len(run) - 1))
    return out


def lexical_search(db: Session, text: str, limit: int = 10) -> list[ChunkHit]:
    """備用檢索。回傳 0～1 的涵蓋率（問題裡有多少比例的「重要詞」出現在段落裡），由高到低，只列有命中的。"""
    query = tokens(text)
    if not query:
        return []
    rows = db.query(Chunk.chunk_id, Chunk.heading_path, Chunk.text).filter(Chunk.is_active.is_(True)).all()
    if not rows:
        return []
    chunk_tokens = {cid: tokens(" ".join(path or []) + " " + body) for cid, path, body in rows}
    n = len(rows)
    df = {w: sum(1 for ts in chunk_tokens.values() if w in ts) for w in query}
    weight = {w: math.log((n + 1) / (df[w] + 1)) + 1.0 for w in query}  # 越少段出現的詞越重要
    total = sum(weight.values())
    hits = []
    for cid, ts in chunk_tokens.items():
        got = sum(weight[w] for w in query if w in ts)
        if got > 0:
            hits.append(ChunkHit(cid, got / total))
    hits.sort(key=lambda h: (-h.score, h.chunk_id))
    return hits[:limit]


# ───────────────────────── 整份文件的統計（後台用） ─────────────────────────


def document_stats(db: Session) -> dict[int, dict]:
    """每份文件的段落數：{document_id: {chunks, active, embedded}}"""
    rows = (
        db.query(
            Chunk.document_id,
            func.count(Chunk.chunk_id),
            func.sum(case((Chunk.is_active.is_(True), 1), else_=0)),
            func.sum(case((Chunk.embedding.isnot(None), 1), else_=0)),
        )
        .group_by(Chunk.document_id)
        .all()
    )
    return {d: {"chunks": int(c), "active": int(a or 0), "embedded": int(e or 0)} for d, c, a, e in rows}


__all__ = [
    "ChunkHit",
    "embed_chunks",
    "embedding_input",
    "has_active_chunks",
    "has_embeddings",
    "label",
    "lexical_search",
    "rerank",
    "reset_embeddings",
    "search",
    "source_line",
    "tokens",
]
