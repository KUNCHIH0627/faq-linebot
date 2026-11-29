"""命令列工具：python -m app.seed／app.embed／app.create_db。直接呼叫它們的 main()，Gemini 用假的。"""
import sys

import pytest

from app import create_db, embed
from app import seed as seed_cli
from app.core.database import Base, engine
from app.models.faq import Course, Faq
from app.models.knowledge import Chunk
from app.services import ai, knowledge

from .kbsupport import kb, provider, small_chunks  # noqa: F401  fixtures


def run(module, monkeypatch, *argv):
    monkeypatch.setattr(sys, "argv", [module.__name__, *argv])
    module.main()


@pytest.fixture
def empty_tables():
    """conftest 已經匯入過範例資料；測 seed 指令要從空的資料表開始。"""
    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)


# ───────────────────────── python -m app.seed ─────────────────────────


def test_seed_cli_imports_only_courses_by_default(db, empty_tables, monkeypatch, capsys):
    run(seed_cli, monkeypatch)
    assert db.query(Course).count() == 2 and db.query(Faq).count() == 0
    assert "/admin/kb" in capsys.readouterr().out  # 告訴使用者下一步是上傳教材
    run(seed_cli, monkeypatch)  # 重複執行不會重複匯入
    assert db.query(Course).count() == 2
    assert "略過" in capsys.readouterr().out


def test_seed_cli_sample_faqs_are_opt_in(db, empty_tables, monkeypatch, capsys):
    run(seed_cli, monkeypatch, "--sample-faqs")
    assert db.query(Course).count() == 2 and db.query(Faq).count() == len(seed_cli.SAMPLES)
    assert "範例 FAQ" in capsys.readouterr().out


def test_seed_function_default_still_includes_faqs_for_tests(db):
    assert db.query(Faq).count() == len(seed_cli.SAMPLES)  # conftest 用 seed(db) 的預設值


# ───────────────────────── python -m app.embed ─────────────────────────


def test_embed_cli_fills_missing_vectors_for_faqs_and_chunks(db, kb, provider, monkeypatch, capsys):
    knowledge.reset_embeddings(db)  # kb 已經算好向量，先清掉
    db.query(Faq).update({Faq.embedding: None})
    db.commit()
    run(embed, monkeypatch)
    out = capsys.readouterr().out
    assert f"FAQ：已更新 {len(seed_cli.SAMPLES)} 則" in out
    assert "教材段落：已算 4 段，還剩 0 段" in out and "向量引擎：python" in out
    assert db.query(Chunk).filter(Chunk.embedding.is_(None)).count() == 0
    assert db.query(Faq).filter(Faq.embedding.is_(None)).count() == 0


def test_embed_cli_does_nothing_when_everything_is_embedded_and_force_recomputes(db, kb, provider, monkeypatch, capsys):
    run(embed, monkeypatch)
    assert "沒有需要計算" in capsys.readouterr().out
    before = len([c for c in provider.calls if c[0] == "embed" and c[1] == "RETRIEVAL_DOCUMENT"])
    run(embed, monkeypatch, "--force")
    out = capsys.readouterr().out
    assert "教材段落：已算 4 段" in out
    after = len([c for c in provider.calls if c[0] == "embed" and c[1] == "RETRIEVAL_DOCUMENT"])
    assert after > before  # 真的重新呼叫了 embedding


def test_embed_cli_needs_a_key(monkeypatch):
    monkeypatch.setattr(ai, "get_provider", lambda: None)
    with pytest.raises(SystemExit, match="GEMINI_API_KEY"):
        run(embed, monkeypatch)


def test_embed_cli_reports_gemini_failure_without_a_traceback(db, kb, provider, monkeypatch):
    knowledge.reset_embeddings(db)
    provider.fail_embed = True
    with pytest.raises(SystemExit, match="失敗"):
        run(embed, monkeypatch)


# ───────────────────────── python -m app.create_db ─────────────────────────


def test_create_db_cli_creates_all_tables_and_reports_the_vector_engine(monkeypatch, capsys):
    if engine.dialect.name != "sqlite":
        pytest.skip("只在 SQLite 上測（PostgreSQL 版會去連 postgres 資料庫）")
    run(create_db, monkeypatch)
    out = capsys.readouterr().out
    for table in ("document", "chunk", "chat_chunk"):
        assert table in out
    assert "向量引擎：Python" in out
