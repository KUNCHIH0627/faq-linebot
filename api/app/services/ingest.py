"""上傳教材：把 md 存成 document，切成 chunk 存起來。

這一步不呼叫 AI、不需要網路：上傳一定會成功或乾淨地失敗。算向量是下一步（services/knowledge.embed_chunks），
分開做的原因是 Gemini 偶爾會逾時，不能因為這樣就讓老師上傳的教材整份丟掉。
"""
from dataclasses import dataclass, field

from sqlalchemy.orm import Session

from ..core import config
from ..models.faq import Course
from ..models.knowledge import Chunk, Document
from .chunker import chunk_markdown, content_hash

ALLOWED_EXTENSIONS = (".md", ".markdown", ".txt")
MAX_FILENAME_CHARS = 200


class IngestError(Exception):
    """上傳不成功。message 可以直接顯示給管理者；status 是建議的 HTTP 狀態碼。"""

    def __init__(self, message: str, status: int = 422):
        super().__init__(message)
        self.message = message
        self.status = status


@dataclass
class SaveResult:
    document: Document
    chunk_count: int
    empty_sections: list[list[str]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    replaced: str | None = None  # 被取代的舊文件檔名


def decode_markdown(raw: bytes) -> str:
    if not raw or not raw.strip():
        raise IngestError("檔案是空的")
    if b"\x00" in raw[:8192]:
        raise IngestError("這看起來不是文字檔（含有二進位內容），請上傳 .md 檔")
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise IngestError("檔案不是 UTF-8 編碼，請用編輯器（例如 VS Code）另存成 UTF-8 再上傳") from None
    if not text.strip():
        raise IngestError("檔案是空的")
    return text


def clean_filename(name: str | None) -> str:
    """只留檔名（去掉路徑與控制字元），並確認副檔名。"""
    name = (name or "").replace("\\", "/").rsplit("/", 1)[-1]
    name = "".join(ch for ch in name if ch.isprintable()).strip()
    if not name or name in {".", ".."}:
        raise IngestError("缺少檔名")
    lower = name.lower()
    ext = next((e for e in ALLOWED_EXTENSIONS if lower.endswith(e)), None)
    if ext is None:
        raise IngestError("只接受 .md／.markdown／.txt 檔")
    if len(name) > MAX_FILENAME_CHARS:
        name = name[: MAX_FILENAME_CHARS - len(ext)] + ext
    return name


def default_params() -> dict:
    return {
        "max_chars": config.chunk_max_chars(),
        "overlap_chars": config.chunk_overlap_chars(),
        "min_chars": config.chunk_min_chars(),
    }


def save_document(
    db: Session,
    *,
    filename: str,
    raw: bytes,
    course_code: str | None = None,
    replace: bool = False,
    params: dict | None = None,
) -> SaveResult:
    """存入一份教材並切段。同一份內容不能重複上傳；同檔名但內容不同時，要明確指定 replace 才會取代舊版
    （舊版的段落與它的檢索紀錄會一併刪除，換成新版）。取代是在同一個交易裡做的，失敗的話舊版原封不動。"""
    text = decode_markdown(raw)
    filename = clean_filename(filename)

    course_id = None
    if course_code:
        course = db.query(Course).filter(Course.code == course_code).first()
        if not course:
            raise IngestError(f"找不到課程代碼「{course_code}」，請先在課程裡建立")
        course_id = course.course_id

    digest = content_hash(text)
    same = db.query(Document).filter(Document.content_hash == digest).first()
    if same:
        raise IngestError(f"這份內容已經上傳過了（文件 #{same.document_id}「{same.filename}」）", status=409)
    old = db.query(Document).filter(Document.filename == filename).first()
    if old and not replace:
        raise IngestError(
            f"已經有同名的文件「{filename}」（#{old.document_id}），但內容不一樣。要用新版取代舊版，請勾選「取代同名舊版」。",
            status=409,
        )

    used_params = {**default_params(), **(params or {})}
    try:
        result = chunk_markdown(text, **used_params)
    except ValueError as e:
        raise IngestError(f"切段參數不合法：{e}") from e
    if not result.chunks:
        raise IngestError("切不出任何段落：檔案裡沒有可以當教材的內容（只有標題或空白？）")

    try:
        if old:
            db.delete(old)
            db.flush()
        doc = Document(
            course_id=course_id,
            filename=filename,
            content_hash=digest,
            raw_text=text,
            byte_size=len(raw),
            line_count=len(text.splitlines()),
            chunk_params=used_params,
        )
        db.add(doc)
        db.flush()
        db.add_all(
            Chunk(
                document_id=doc.document_id,
                chunk_index=c.index,
                heading_path=list(c.heading_path),
                anchor=c.anchor,
                text=c.text,
                start_line=c.start_line,
                end_line=c.end_line,
                has_code=c.has_code,
                char_count=c.char_count,
                content_hash=content_hash(c.text),
            )
            for c in result.chunks
        )
        db.commit()
    except Exception:
        db.rollback()
        raise
    return SaveResult(
        document=doc,
        chunk_count=len(result.chunks),
        empty_sections=[list(p) for p in result.empty_sections],
        warnings=list(result.warnings),
        replaced=old.filename if old else None,
    )


def delete_document(db: Session, document_id: int) -> bool:
    """刪除文件，連同它的段落（含向量）與這些段落的檢索紀錄。回傳是否真的刪了。"""
    doc = db.get(Document, document_id)
    if not doc:
        return False
    db.delete(doc)
    db.commit()
    return True
