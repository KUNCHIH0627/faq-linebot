"""pgvector 引擎。只有在真的 PostgreSQL 上才會跑，其他情況（預設的 SQLite）自動跳過：

    TEST_DATABASE_URL=postgresql://使用者:密碼@localhost:5432/faq_test python -m pytest tests/test_pgvector.py

資料庫要先安裝 pgvector，而且測試用的使用者要是超級使用者（才能 CREATE EXTENSION vector）。
想連「沒權限建立擴充」的退回路徑一起測，再設 TEST_PLAIN_DATABASE_URL（一般使用者、資料庫名稱以 _test 結尾）。
"""
import os

import pytest
from sqlalchemy import create_engine, text

from app.core.database import Base, engine
from app.services import bot, vectorstore
from app.services.vectorstore import VectorStoreError

from .kbsupport import JOIN, add_document, chunk_id, embed_all, kb, provider, small_chunks  # noqa: F401


@pytest.fixture
def pg(monkeypatch):
    """打開 pgvector 引擎。假的 Gemini 是 128 維，所以 embedding_vec 也建成 vector(128)。"""
    if engine.dialect.name != "postgresql":
        pytest.skip("需要 PostgreSQL（設定 TEST_DATABASE_URL）")
    monkeypatch.setenv("VECTOR_BACKEND", "auto")
    monkeypatch.setenv("EMBED_DIM", "128")
    info = vectorstore.ensure_schema(engine)  # 每個測試開始時資料表是新建的，欄位要重建
    if info["backend"] != "pgvector":
        pytest.skip("這個資料庫用不了 pgvector：" + info["reason"])
    yield info
    monkeypatch.setenv("VECTOR_BACKEND", "python")
    vectorstore.ensure_schema(engine)


def scalar(db, sql, **params):
    return db.execute(text(sql), params).scalar()


def test_schema_has_extension_vector_column_and_hnsw_index(pg, db):
    assert pg == {"backend": "pgvector", "reason": "", "index": "hnsw", "dim": 128}
    assert scalar(db, "SELECT extversion FROM pg_extension WHERE extname = 'vector'")
    assert scalar(
        db,
        "SELECT format_type(atttypid, atttypmod) FROM pg_attribute "
        "WHERE attrelid = 'chunk'::regclass AND attname = 'embedding_vec'",
    ) == "vector(128)"
    indexdef = scalar(db, "SELECT indexdef FROM pg_indexes WHERE indexname = :n", n=vectorstore.INDEX_NAME)
    assert "hnsw" in indexdef and "vector_cosine_ops" in indexdef
    assert vectorstore.ensure_schema(engine)["backend"] == "pgvector"  # 重複呼叫沒問題


def test_embeddings_are_written_to_both_json_and_the_vector_column(pg, db, kb):
    assert scalar(db, "SELECT count(*) FROM chunk WHERE embedding_vec IS NOT NULL AND embedding IS NOT NULL") == 4
    assert scalar(db, "SELECT vector_dims(embedding_vec) FROM chunk LIMIT 1") == 128


def test_pgvector_gives_the_same_ranking_and_scores_as_the_python_engine(pg, db, kb, provider, monkeypatch):
    for question in ["JOIN 是什麼", "怎麼安裝 FastAPI", "作業怎麼繳交", "學校餐廳幾點開"]:
        q = provider.embed([question], "RETRIEVAL_QUERY")[0]
        via_pg = vectorstore.nearest(db, q, 10)
        monkeypatch.setenv("VECTOR_BACKEND", "python")
        via_py = vectorstore.nearest(db, q, 10)
        monkeypatch.setenv("VECTOR_BACKEND", "auto")
        assert [c for c, _ in via_pg] == [c for c, _ in via_py]
        assert [s for _, s in via_pg] == pytest.approx([s for _, s in via_py], abs=1e-5)
    assert len(vectorstore.nearest(db, q, 2)) == 2


def test_inactive_chunks_are_skipped_by_the_database_query(pg, db, kb, provider):
    db.execute(text("UPDATE chunk SET is_active = false WHERE chunk_id = :c"), {"c": chunk_id(db, JOIN)})
    db.commit()
    q = provider.embed(["JOIN 是什麼"], "RETRIEVAL_QUERY")[0]
    assert chunk_id(db, JOIN) not in [c for c, _ in vectorstore.nearest(db, q, 10)]


def test_sync_rebuilds_the_vector_copy_from_the_json_original(pg, db, kb, provider):
    db.execute(text("UPDATE chunk SET embedding_vec = NULL"))
    db.commit()
    q = provider.embed(["JOIN 是什麼"], "RETRIEVAL_QUERY")[0]
    assert vectorstore.nearest(db, q, 10) == []
    assert vectorstore.sync(db) == 4
    assert vectorstore.nearest(db, q, 10)[0][0] == chunk_id(db, JOIN)
    assert vectorstore.sync(db) == 0  # 都同步了，不會重做


def test_changing_embed_dim_rebuilds_the_column(pg, db, kb, provider, monkeypatch):
    monkeypatch.setenv("EMBED_DIM", "64")
    assert vectorstore.ensure_schema(engine)["dim"] == 64
    assert scalar(
        db,
        "SELECT format_type(atttypid, atttypmod) FROM pg_attribute "
        "WHERE attrelid = 'chunk'::regclass AND attname = 'embedding_vec'",
    ) == "vector(64)"
    assert vectorstore.sync(db) == 0  # JSON 正本是 128 維，放不進 64 維的欄位，不會硬塞
    monkeypatch.setenv("EMBED_DIM", "128")
    assert vectorstore.ensure_schema(engine)["dim"] == 128
    assert vectorstore.sync(db) == 4  # 換回來之後從正本補齊


def test_wrong_dimension_is_a_clear_error_and_the_session_stays_usable(pg, db, kb):
    with pytest.raises(VectorStoreError, match="pgvector 查詢失敗"):
        vectorstore.nearest(db, [0.1] * 5, 3)
    assert scalar(db, "SELECT count(*) FROM chunk") == 4  # rollback 之後 session 還能用
    with pytest.raises(VectorStoreError, match="寫入 pgvector 失敗"):
        vectorstore.store_embeddings(db, [(chunk_id(db, JOIN), [0.1] * 5)], "m")
    assert scalar(db, "SELECT json_array_length(embedding) FROM chunk WHERE chunk_id = :c", c=chunk_id(db, JOIN)) == 128


def test_reset_clears_both_copies(pg, db, kb):
    vectorstore.clear_embeddings(db)
    assert scalar(db, "SELECT count(*) FROM chunk WHERE embedding IS NOT NULL OR embedding_vec IS NOT NULL") == 0


def test_the_whole_bot_runs_on_pgvector(pg, client, db, kb, provider):
    d = client.post("/api/ask", json={"text": "JOIN 是什麼"}).json()
    assert d["vector_backend"] == "pgvector" and d["answered"] and d["chunks"][0]["chunk_id"] == chunk_id(db, JOIN)
    assert client.get("/api/health").json()["vector_backend"] == "pgvector"
    assert client.get("/api/knowledge/status").json()["vector"]["index"] == "hnsw"
    reply = bot.handle_text(db, "UA", "JOIN 是什麼")
    assert reply.chat_id is not None and "📖 出處" in reply.text


# ───────────────────────── 沒有權限／沒有 pgvector 時 ─────────────────────────


@pytest.fixture
def plain_engine():
    """另一個資料庫、一般使用者（不能建立擴充）。"""
    url = os.getenv("TEST_PLAIN_DATABASE_URL")
    if not url:
        pytest.skip("沒有設定 TEST_PLAIN_DATABASE_URL")
    if not url.split("?")[0].endswith("_test"):
        raise RuntimeError("TEST_PLAIN_DATABASE_URL 的資料庫名稱必須以 _test 結尾。")
    eng = create_engine(url.replace("postgresql://", "postgresql+psycopg://", 1))
    Base.metadata.drop_all(eng)
    Base.metadata.create_all(eng)
    yield eng
    Base.metadata.drop_all(eng)
    eng.dispose()


def test_user_without_permission_to_create_the_extension_falls_back_to_python(plain_engine, monkeypatch):
    with plain_engine.connect() as c:
        if c.execute(text("SELECT 1 FROM pg_extension WHERE extname = 'vector'")).first():
            pytest.skip("這個資料庫已經有 vector 擴充，無法測「沒有擴充」的情況")
    try:
        monkeypatch.setenv("VECTOR_BACKEND", "auto")
        info = vectorstore.ensure_schema(plain_engine)
        assert info["backend"] == "python" and "permission" in info["reason"]
        assert vectorstore.backend() == "python"  # 服務照常運作，只是用 Python 算

        monkeypatch.setenv("VECTOR_BACKEND", "pgvector")  # 明確要求 pgvector 就不偷偷退回，並且告訴你怎麼辦
        with pytest.raises(RuntimeError, match="CREATE EXTENSION vector"):
            vectorstore.ensure_schema(plain_engine)
    finally:
        monkeypatch.setenv("VECTOR_BACKEND", "python")
        vectorstore.ensure_schema(engine)
