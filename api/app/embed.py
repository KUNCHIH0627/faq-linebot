"""手動計算向量：  python -m app.embed [--force]
替「還沒有向量」的 FAQ（舊版）與教材段落（知識庫）算語意向量。
平常不用手動跑：網頁上傳教材後會自動算，伺服器啟動時也會把缺的補齊。
--force：全部重算（換了 GEMINI_EMBED_MODEL、EMBED_DIM，或把 EMBEDDING_PROVIDER 在 gemini／local 之間切換之後一定要做）。"""
import argparse

from . import models  # noqa: F401
from .core.database import SessionLocal, engine
from .services import ai, knowledge, retriever, vectorstore

BATCH = 50  # Gemini 一次最多算 50 筆


def main() -> None:
    parser = argparse.ArgumentParser(description="計算 FAQ 與教材段落的語意向量")
    parser.add_argument("--force", action="store_true", help="全部重算")
    args = parser.parse_args()

    provider = ai.get_provider()
    if not provider:
        raise SystemExit("沒有可用的 embedding：請設定 GEMINI_API_KEY，或設定 EMBEDDING_PROVIDER=local（本機開源模型）。SEARCH_MODE=keyword 時不算向量。")
    try:
        vectorstore.ensure_schema(engine)  # 先決定向量引擎，算出來的向量才會同時寫進 pgvector 欄位
    except RuntimeError as e:
        raise SystemExit(f"失敗：{e}")

    db = SessionLocal()
    try:
        n = retriever.ensure_embeddings(db, provider, force=args.force)
        print(f"FAQ：已更新 {n} 則的向量。")

        if args.force:
            knowledge.reset_embeddings(db)
        copied = vectorstore.sync(db)  # 後來才裝 pgvector 時，把已有的向量複製到 pgvector 欄位
        if copied:
            print(f"教材段落：已把 {copied} 段既有的向量複製到 pgvector。")
        done_total = 0
        while True:
            done, remaining = knowledge.embed_chunks(db, provider, limit=BATCH)
            done_total += done
            if done:
                print(f"教材段落：已算 {done_total} 段，還剩 {remaining} 段")
            if not remaining or not done:
                break
        if not done_total:
            print("教材段落：沒有需要計算的。")
        print(f"向量引擎：{vectorstore.backend()}")
    except ai.AIError as e:
        raise SystemExit(f"失敗：{e}")
    finally:
        db.close()


if __name__ == "__main__":
    main()
