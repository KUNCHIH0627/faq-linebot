"""本機 embedding（開源模型 + ONNX）的測試。
用一個「假的小模型」（字元查表→向量，只為了測載入、切字、平均、正規化的流程），不需要下載真的模型。
沒裝 onnxruntime / tokenizers / onnx 時整個檔案自動跳過。"""
import pytest

pytest.importorskip("onnxruntime")
pytest.importorskip("tokenizers")
pytest.importorskip("onnx")

from app.core import config  # noqa: E402
from app.services import ai, knowledge, localembed  # noqa: E402

from .kbsupport import add_document, embed_all, small_chunks  # noqa: E402,F401
from .make_fake_onnx import make  # noqa: E402


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


@pytest.fixture
def model_dir(tmp_path, monkeypatch):
    d = tmp_path / "fake-e5"
    d.mkdir()
    make(str(d))
    monkeypatch.setenv("EMBEDDING_PROVIDER", "local")
    monkeypatch.setenv("LOCAL_EMBED_MODEL_DIR", str(d))
    monkeypatch.setenv("LOCAL_EMBED_DIM", "16")
    monkeypatch.setenv("GEMINI_API_KEY", "")
    localembed._cache.clear()
    yield d
    localembed._cache.clear()


def test_embeddings_are_normalized_and_deterministic(model_dir):
    emb = localembed.get_embedder()
    a, b, c = emb.embed(["什麼是 ASGI", "uvicorn 502 錯誤", "什麼是 ASGI"], "RETRIEVAL_QUERY")
    assert len(a) == 16
    assert dot(a, a) == pytest.approx(1.0, abs=1e-5)  # 長度正規化後，自己和自己的 cosine = 1
    assert dot(a, c) == pytest.approx(1.0, abs=1e-5)  # 同樣的字 → 同樣的向量
    assert dot(a, b) < 0.99


def test_query_and_passage_prefixes_change_the_vector(model_dir):
    emb = localembed.get_embedder()
    q = emb.embed(["JOIN"], "RETRIEVAL_QUERY")[0]
    p = emb.embed(["JOIN"], "RETRIEVAL_DOCUMENT")[0]
    assert dot(q, p) < 0.999  # e5 的 "query: " / "passage: " 前綴有生效


def test_batches_give_same_result_as_one_by_one(model_dir):
    emb = localembed.get_embedder()
    texts = [f"第 {i} 段教材內容 JOIN 與 ASGI" for i in range(20)]  # 超過一個批次（8）
    batch = emb.embed(texts, "RETRIEVAL_DOCUMENT")
    single = [emb.embed([t], "RETRIEVAL_DOCUMENT")[0] for t in texts]
    assert all(dot(x, y) == pytest.approx(1.0, abs=1e-4) for x, y in zip(batch, single))


def test_provider_uses_local_embed_without_gemini_key(model_dir):
    p = ai.get_provider()
    assert p is not None  # 沒有 GEMINI_API_KEY，但有本機 embedding，檢索仍可用
    assert p.embed_model == "local:fake-e5"
    assert config.embed_dim() == 16
    assert len(p.embed(["測試"], "RETRIEVAL_QUERY")[0]) == 16
    with pytest.raises(ai.AIError):  # 沒有金鑰就不能產生回答（上層會改回教材原文摘錄）
        p.generate("sys", "user")


def test_wrong_dim_setting_gives_a_clear_error(model_dir, monkeypatch):
    monkeypatch.setenv("LOCAL_EMBED_DIM", "384")
    localembed._cache.clear()
    with pytest.raises(localembed.LocalEmbedError, match="改成 16"):
        localembed.get_embedder()


def test_missing_model_folder_becomes_ai_error(model_dir, monkeypatch, tmp_path):
    monkeypatch.setenv("LOCAL_EMBED_MODEL_DIR", str(tmp_path / "nope"))
    localembed._cache.clear()
    with pytest.raises(ai.AIError, match="本機 embedding 不能用"):
        ai.get_provider().embed(["x"], "RETRIEVAL_QUERY")


def test_gemini_is_default_and_unchanged(monkeypatch):
    monkeypatch.delenv("EMBEDDING_PROVIDER", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    monkeypatch.delenv("EMBED_DIM", raising=False)
    p = ai.get_provider()
    assert p.local_embed is False and config.embed_dim() == 768
    assert config.embed_model_label() == config.gemini_embed_model()


def test_knowledge_search_end_to_end_with_local_embeddings(db, model_dir, small_chunks):
    p = ai.get_provider()
    doc = add_document(db)
    embed_all(db, p)
    hits = knowledge.search(db, p, "什麼是 JOIN 的用法", 4)
    assert hits and len(hits) == 4
    top = [h.score for h in hits]
    assert top == sorted(top, reverse=True)
