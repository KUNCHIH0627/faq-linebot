from datetime import datetime
from typing import Optional

from pydantic import BaseModel, Field


class KeywordIn(BaseModel):
    word: str
    weight: int = Field(3, ge=1)


class FaqCreate(BaseModel):
    question: str = Field(min_length=1, max_length=300)
    answer: str = Field(min_length=1)
    is_active: bool = True
    course_codes: list[str] = Field(min_length=1)  # 例如 ["DB", "WEB"]，課程要先存在
    keywords: list[KeywordIn] = []


class CourseCreate(BaseModel):
    code: str = Field(min_length=1, max_length=20)
    name: str = Field(min_length=1, max_length=50)


class CourseResponse(BaseModel):
    code: str
    name: str


class FaqResponse(BaseModel):
    faq_id: int
    question: str
    answer: str
    is_active: bool
    courses: list[CourseResponse]
    keywords: list[KeywordIn]  # word 是正規化後的字串
    has_embedding: bool  # 語意向量算好了嗎（沒有的話 RAG 找不到這則）
    since: Optional[datetime] = None


class AskRequest(BaseModel):
    text: str = Field(min_length=1, max_length=1000)
