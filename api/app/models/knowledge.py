"""教材知識庫的資料表（RAG 的「資料」那一層）。

  document   一份上傳的 md 教材（原文整份存著，之後可以對照、重切）
  chunk      從 document 切出來的一段：原文、標題路徑、行號、語意向量（embedding）
  chat_chunk 每次提問檢索到了哪些段：相似度分數、名次、有沒有交給 LLM —— 這張表讓 RAG 的過程看得見

關聯：course 1─N document 1─N chunk 1─N chat_chunk N─1 chat
向量：chunk.embedding 是 JSON 陣列（SQLite／沒裝 pgvector 時也能跑）。PostgreSQL 有裝 pgvector 時，
      程式會再多建一個 embedding_vec vector(維度) 欄位和 HNSW 索引，用 <=> 運算子做相似度搜尋
      （見 services/vectorstore.py）。那個欄位不寫在這裡，因為沒有 pgvector 的資料庫不能有 vector 型別。
"""
from sqlalchemy import (
    JSON,
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    false,
    func,
    true,
)
from sqlalchemy.orm import relationship

from ..core.database import Base


class Document(Base):
    """一份上傳的 md 教材。"""

    __tablename__ = "document"

    document_id = Column(Integer, primary_key=True)
    # 這份教材屬於哪一門課；課程被刪掉時文件保留，只是不再標示課程
    course_id = Column(Integer, ForeignKey("course.course_id", ondelete="SET NULL"), nullable=True, index=True)
    filename = Column(String(200), nullable=False)
    content_hash = Column(String(64), nullable=False, index=True)  # 內容的 sha256：同一份內容不會被上傳兩次
    raw_text = Column(Text, nullable=False)  # 原文整份留著：chunk 的行號就是指這份文字的行號
    byte_size = Column(Integer, nullable=False)
    line_count = Column(Integer, nullable=False)
    chunk_params = Column(JSON, nullable=False)  # 切段時用的 max／overlap／min，之後才知道這批段落怎麼來的
    uploaded_at = Column(DateTime, server_default=func.now())

    course = relationship("Course")
    # passive_deletes：刪文件時交給資料庫的 ON DELETE CASCADE 一次刪掉段落，不用先把每段（含向量）讀進記憶體
    chunks = relationship(
        "Chunk", back_populates="document", cascade="all, delete-orphan", passive_deletes=True,
        order_by="Chunk.chunk_index",
    )


class Chunk(Base):
    """教材切出來的一段。回答時給 LLM 的就是這裡的 text（原文，一字不改）。"""

    __tablename__ = "chunk"

    chunk_id = Column(Integer, primary_key=True)
    document_id = Column(Integer, ForeignKey("document.document_id", ondelete="CASCADE"), nullable=False)
    chunk_index = Column(Integer, nullable=False)  # 在文件裡的順序，從 0 開始
    heading_path = Column(JSON, nullable=False)  # 標題路徑，例如 ["W03", "Part 1", "1.3 環境安裝"]
    anchor = Column(String(200), nullable=True)
    text = Column(Text, nullable=False)
    start_line = Column(Integer, nullable=False)  # 在 document.raw_text 的行號（從 1 算起）
    end_line = Column(Integer, nullable=False)
    has_code = Column(Boolean, nullable=False, default=False, server_default=false())
    char_count = Column(Integer, nullable=False)
    content_hash = Column(String(64), nullable=False)
    # 管理者可以停用：例如只給老師看的段落。停用的段落不會被檢索到
    is_active = Column(Boolean, nullable=False, default=True, server_default=true())
    # 語意向量（衍生資料：由「標題路徑 + 內容」算出來）。NULL = 還沒算
    embedding = Column(JSON(none_as_null=True), nullable=True)
    embedding_model = Column(String(100), nullable=True)

    document = relationship("Document", back_populates="chunks")

    __table_args__ = (
        UniqueConstraint("document_id", "chunk_index", name="uq_chunk_document_index"),
        Index("idx_chunk_active", "is_active"),
    )


class ChatChunk(Base):
    """這次提問，向量檢索撈到了哪些段（前 N 名候選全部記錄）。

    rank：相似度名次，1 = 最像。score：cosine 相似度。
    used：有沒有交給 LLM 當回答的依據。used 為真的才算「這題有答出來」，
          所以統計「回答率」看的是「有沒有 used 的紀錄」，沒答出來的題目也留著候選分數，之後調門檻用。
    """

    __tablename__ = "chat_chunk"

    chat_id = Column(Integer, ForeignKey("chat.chat_id", ondelete="CASCADE"), primary_key=True)
    chunk_id = Column(Integer, ForeignKey("chunk.chunk_id", ondelete="CASCADE"), primary_key=True)
    score = Column(Float, nullable=False)
    rank = Column(Integer, nullable=False)
    used = Column(Boolean, nullable=False, default=False, server_default=false())
    # 這筆分數怎麼來的：vector = 向量檢索（score 是 cosine 相似度）；lexical = 備用的關鍵字比對（score 是 0～1 的涵蓋率）。
    # 兩種分數的意思不同，調門檻、算 Recall 時只能看 vector 的
    method = Column(String(10), nullable=False, default="vector", server_default="vector")
    is_helpful = Column(Boolean, nullable=True)  # 使用者回饋，記在最主要的那一段；還沒回饋就是 NULL

    __table_args__ = (Index("idx_chat_chunk_chunk_rank", "chunk_id", "rank"),)
