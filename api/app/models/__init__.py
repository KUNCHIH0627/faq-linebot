from .faq import (  # noqa: F401  讓 Base.metadata 認得這些資料表
    Chat,
    ChatFaq,
    ChatKeyword,
    Course,
    Faq,
    FaqCourse,
    FaqKeyword,
    Keyword,
    Member,
)
from .knowledge import ChatChunk, Chunk, Document  # noqa: F401
from .evaluation import EvalQuestion, EvalResult, EvalRun, EvalSet  # noqa: F401
