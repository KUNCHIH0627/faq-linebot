"""資料表定義（ER 模型）。

實體表：course、faq、keyword、member、chat
關聯表：faq_course（FAQ ↔ 課程，多對多）、faq_keyword（FAQ ↔ 關鍵字，帶 weight）、
        chat_faq（提問 ↔ 回覆的 FAQ，帶 score、rank、is_helpful）、chat_keyword（提問命中的關鍵字）
        member 與 chat 是一對多：一位使用者提出很多次對話（chat.member_id）。
「這次有沒有答出來」不存在 chat 上，而是看 chat_faq 有沒有紀錄。
"""
from sqlalchemy import (
    JSON,
    Boolean,
    CheckConstraint,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    func,
    true,
)
from sqlalchemy.orm import relationship

from ..core.database import Base


class Course(Base):
    __tablename__ = "course"

    course_id = Column(Integer, primary_key=True)
    code = Column(String(20), unique=True, nullable=False)  # 例如：DB、WEB
    name = Column(String(50), nullable=False)  # 例如：資料庫系統


class Faq(Base):
    """一則常見問答。屬於哪些課程看 faq_course，關鍵字看 faq_keyword。"""

    __tablename__ = "faq"

    faq_id = Column(Integer, primary_key=True)
    question = Column(String(300), nullable=False)
    answer = Column(Text, nullable=False)
    is_active = Column(Boolean, nullable=False, default=True, server_default=true())
    # embedding：語意向量（一串數字），RAG 用它比對「意思像不像」。
    # 由 question + answer 算出來（衍生屬性），所以內容一改就清掉、重算；JSON 格式，PostgreSQL / SQLite 通用
    embedding = Column(JSON(none_as_null=True), nullable=True)
    since = Column(DateTime, server_default=func.now())

    courses = relationship("Course", secondary="faq_course", order_by="Course.course_id")
    keyword_links = relationship(
        "FaqKeyword", cascade="all, delete-orphan", order_by="FaqKeyword.keyword_id"
    )


class Keyword(Base):
    """word 存正規化後的字串（小寫、無標點空白），UNIQUE 才不會因寫法不同而重複。"""

    __tablename__ = "keyword"

    keyword_id = Column(Integer, primary_key=True)
    word = Column(String(100), unique=True, nullable=False)


class Member(Base):
    """LINE 使用者。只存 LINE 給的 userId，不存姓名、頭像等個資。"""

    __tablename__ = "member"

    member_id = Column(Integer, primary_key=True)
    line_user_id = Column(String(64), unique=True, nullable=False)
    since = Column(DateTime, server_default=func.now())


class Chat(Base):
    """每次有人在 LINE 問問題就記一筆（問題與實際回覆的內容）。"""

    __tablename__ = "chat"

    chat_id = Column(Integer, primary_key=True)
    # 可為空：LINE 在某些情況（例如群組）拿不到 userId；使用者被刪除時對話保留
    member_id = Column(Integer, ForeignKey("member.member_id", ondelete="SET NULL"), nullable=True, index=True)
    question_text = Column(Text, nullable=False)
    answer_text = Column(Text, nullable=True)  # 實際回覆給使用者的內容（RAG 時是 LLM 產生的）
    since = Column(DateTime, server_default=func.now())

    member = relationship("Member")


class FaqCourse(Base):
    __tablename__ = "faq_course"

    faq_id = Column(Integer, ForeignKey("faq.faq_id", ondelete="CASCADE"), primary_key=True)
    course_id = Column(Integer, ForeignKey("course.course_id", ondelete="CASCADE"), primary_key=True)

    __table_args__ = (Index("idx_faq_course_course", "course_id"),)


class FaqKeyword(Base):
    __tablename__ = "faq_keyword"

    faq_id = Column(Integer, ForeignKey("faq.faq_id", ondelete="CASCADE"), primary_key=True)
    keyword_id = Column(Integer, ForeignKey("keyword.keyword_id", ondelete="CASCADE"), primary_key=True)
    weight = Column(Integer, nullable=False, default=3, server_default="3")

    keyword = relationship("Keyword")

    __table_args__ = (
        CheckConstraint("weight > 0", name="ck_faq_keyword_weight"),
        Index("idx_faq_keyword_keyword", "keyword_id"),
    )


class ChatFaq(Base):
    """這次提問回覆了哪些 FAQ：rank = 1 是答案，rank 2 以後是「你可能還想問」。
    score：RAG 是語意相似度（0～1，越大越像）；退回關鍵字比對時是命中關鍵字的 weight 總和。"""

    __tablename__ = "chat_faq"

    chat_id = Column(Integer, ForeignKey("chat.chat_id", ondelete="CASCADE"), primary_key=True)
    faq_id = Column(Integer, ForeignKey("faq.faq_id", ondelete="CASCADE"), primary_key=True)
    score = Column(Float, nullable=False)
    rank = Column(Integer, nullable=False)
    is_helpful = Column(Boolean, nullable=True)  # 使用者回饋，還沒回饋就是 NULL

    __table_args__ = (Index("idx_chat_faq_faq_rank", "faq_id", "rank"),)


class ChatKeyword(Base):
    __tablename__ = "chat_keyword"

    chat_id = Column(Integer, ForeignKey("chat.chat_id", ondelete="CASCADE"), primary_key=True)
    keyword_id = Column(Integer, ForeignKey("keyword.keyword_id", ondelete="CASCADE"), primary_key=True)
