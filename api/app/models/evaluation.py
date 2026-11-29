"""實驗（benchmark）的資料表：題庫、每次跑分、每一題的結果。

  eval_set       一份題庫，例如「web_benchmark_v1」。題庫建好之後就不要再改題目，要改就另存一份新的（v2），
                 這樣同一份題庫跑出來的分數才能互相比較
  eval_question  題庫裡的一題：問題、正確答案在哪一段（expected）、類型、週次
  eval_run       用某份題庫跑一次分。除了 Recall／MRR 等成績，也把「當時的設定」一起存下來
                 （向量模型、門檻、每份教材的切段參數…），之後才知道這個分數是什麼設定跑出來的
  eval_result    某次跑分裡，某一題的結果：正確段落排第幾名、第 1 名是哪一段、幾分

關聯：eval_set 1─N eval_question
      eval_set 1─N eval_run 1─N eval_result N─1 eval_question
                                 eval_result N─1 chunk（第 1 名的段落）
教材重新上傳時舊的段落會被刪掉，所以 eval_result 除了 top_chunk_id（會變成 NULL），
也把第 1 名的段落名稱存成文字（top_label），舊的結果永遠看得懂。
"""
from sqlalchemy import JSON, Column, DateTime, Float, ForeignKey, Integer, String, Text, UniqueConstraint, func
from sqlalchemy.orm import relationship

from ..core.database import Base


class EvalSet(Base):
    __tablename__ = "eval_set"

    set_id = Column(Integer, primary_key=True)
    name = Column(String(100), unique=True, nullable=False)
    source_filename = Column(String(200), nullable=True)  # 上傳時的檔名，方便對照
    created_at = Column(DateTime, server_default=func.now())

    questions = relationship(
        "EvalQuestion", back_populates="eval_set", cascade="all, delete-orphan", passive_deletes=True,
        order_by="EvalQuestion.position",
    )
    runs = relationship("EvalRun", back_populates="eval_set", cascade="all, delete-orphan", passive_deletes=True)


class EvalQuestion(Base):
    __tablename__ = "eval_question"

    question_id = Column(Integer, primary_key=True)
    set_id = Column(Integer, ForeignKey("eval_set.set_id", ondelete="CASCADE"), nullable=False, index=True)
    position = Column(Integer, nullable=False)  # 在 CSV 裡的順序，從 1 算起
    question = Column(Text, nullable=False)
    expected = Column(JSON, nullable=False)  # 可接受的答案位置（字串清單）；空清單 = 教材裡沒有答案
    qtype = Column(String(30), nullable=True)  # 題目類型：概念、除錯、口語、教材沒有…
    week = Column(String(30), nullable=True)
    note = Column(Text, nullable=True)

    eval_set = relationship("EvalSet", back_populates="questions")

    __table_args__ = (UniqueConstraint("set_id", "position", name="uq_eval_question_position"),)


class EvalRun(Base):
    __tablename__ = "eval_run"

    run_id = Column(Integer, primary_key=True)
    set_id = Column(Integer, ForeignKey("eval_set.set_id", ondelete="CASCADE"), nullable=False, index=True)
    created_at = Column(DateTime, server_default=func.now())
    note = Column(String(200), nullable=True)  # 這次改了什麼，例如「chunk max=500」

    # ---- 當時的設定（快照）----
    embed_model = Column(String(100), nullable=True)
    embed_dim = Column(Integer, nullable=True)
    vector_backend = Column(String(20), nullable=True)  # pgvector / python
    k = Column(Integer, nullable=False)  # 取前幾名候選（CHUNK_CANDIDATES）
    top_k = Column(Integer, nullable=False)  # 交給 LLM 的段數（CHUNK_TOP_K）
    threshold = Column(Float, nullable=False)  # 當時的回答門檻（CHUNK_THRESHOLD）
    documents = Column(JSON, nullable=False)  # [{filename, chunk_params, chunks}]：當時有哪些教材、各自怎麼切

    # ---- 成績 ----
    total = Column(Integer, nullable=False)
    answerable = Column(Integer, nullable=False)
    unanswerable = Column(Integer, nullable=False)
    recall_at_1 = Column(Float, nullable=True)  # 沒有「答得出來」的題目時是 NULL
    recall_at_top_k = Column(Float, nullable=True)
    recall_at_k = Column(Float, nullable=True)
    mrr = Column(Float, nullable=True)
    accuracy_at_threshold = Column(Float, nullable=True)  # 用當時的門檻算的準確率
    best_threshold = Column(Float, nullable=True)
    best_accuracy = Column(Float, nullable=True)
    sweep = Column(JSON, nullable=False)  # 門檻掃描 0.00～1.00 的每一列
    elapsed_seconds = Column(Float, nullable=True)

    eval_set = relationship("EvalSet", back_populates="runs")
    results = relationship("EvalResult", back_populates="run", cascade="all, delete-orphan", passive_deletes=True)


class EvalResult(Base):
    __tablename__ = "eval_result"

    run_id = Column(Integer, ForeignKey("eval_run.run_id", ondelete="CASCADE"), primary_key=True)
    question_id = Column(Integer, ForeignKey("eval_question.question_id", ondelete="CASCADE"), primary_key=True)
    first_hit_rank = Column(Integer, nullable=True)  # 正確段落排第幾名；NULL = 前 k 名都沒有（或這題本來就沒有答案）
    top_score = Column(Float, nullable=False)  # 第 1 名的 cosine 分數
    top_chunk_id = Column(Integer, ForeignKey("chunk.chunk_id", ondelete="SET NULL"), nullable=True)
    top_label = Column(String(300), nullable=False)  # 第 1 名段落的名稱（文字快照）
    candidates = Column(JSON, nullable=False)  # 前 k 名：[{rank, score, ok, chunk_id}]，之後要細看可以用

    run = relationship("EvalRun", back_populates="results")
    question = relationship("EvalQuestion")
