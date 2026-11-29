"""建立資料庫與所有資料表：  python -m app.create_db
1. 如果 DATABASE_URL 是 PostgreSQL：連到系統內建的 postgres 資料庫，建立 URL 最後指定的那個新資料庫（已存在就略過）。
2. 不論 PostgreSQL 或 SQLite：建立所有還不存在的資料表（已存在的不會動）。
3. 決定向量引擎：PostgreSQL 有裝 pgvector 就建好向量欄位與 HNSW 索引；沒有就說明原因（照樣能用，改由 Python 算相似度）。

從舊版升級時（例如刪掉 category、新增 member、faq 多了 embedding），舊表欄位不同，create_all 不會修改它，要用：
    python -m app.create_db --reset
先刪掉舊表與本專案所有資料表再重建。⚠️ 會清空所有資料，無法復原。"""
import argparse

from sqlalchemy import inspect, text

from . import models  # noqa: F401  讓所有資料表定義被載入
from .core.database import DATABASE_URL, Base, engine
from .services import vectorstore

# 舊版才有、新版已經不用的表。question_log 是更早的版本；category 已刪除（被舊的 faq 參照，所以要等 faq 刪掉之後才能刪）
LEGACY_BEFORE = ["question_log"]
LEGACY_AFTER = ["category"]


def create_database() -> None:
    if not DATABASE_URL.startswith("postgresql"):
        print("DATABASE_URL 不是 PostgreSQL，不需要建立資料庫。")
        return

    import psycopg
    from psycopg import sql
    from psycopg.conninfo import conninfo_to_dict, make_conninfo

    info = conninfo_to_dict(DATABASE_URL.replace("postgresql+psycopg://", "postgresql://", 1))
    target = info.get("dbname")
    if not target:
        raise SystemExit("DATABASE_URL 最後面沒有資料庫名稱。")

    info["dbname"] = "postgres"
    with psycopg.connect(make_conninfo(**info), autocommit=True) as conn:
        exists = conn.execute("SELECT 1 FROM pg_database WHERE datname = %s", (target,)).fetchone()
        if exists:
            print(f"資料庫 {target} 已經存在。")
        else:
            conn.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(target)))
            print(f"已建立資料庫 {target}。")


def _drop_legacy(names: list[str]) -> None:
    existing = set(inspect(engine).get_table_names())
    with engine.begin() as conn:
        for name in names:
            if name in existing:
                conn.execute(text(f"DROP TABLE {name}"))
                print(f"已刪除舊表 {name}。")


def drop_all_tables() -> None:
    _drop_legacy(LEGACY_BEFORE)
    Base.metadata.drop_all(bind=engine)
    _drop_legacy(LEGACY_AFTER)
    print("已刪除本專案所有資料表。")


def create_tables() -> None:
    before = set(inspect(engine).get_table_names())
    Base.metadata.create_all(bind=engine)
    for name in Base.metadata.sorted_tables:
        status = "已存在" if name.name in before else "已建立"
        print(f"  {status}：{name.name}")


def setup_vector_engine() -> None:
    try:
        info = vectorstore.ensure_schema(engine)
    except RuntimeError as e:  # 設了 VECTOR_BACKEND=pgvector 卻用不了：直接告訴你怎麼辦
        raise SystemExit(f"❌ {e}")
    if info["backend"] == "pgvector":
        print(f"向量引擎：pgvector（{info['dim']} 維，索引：{info['index'] or '無（版本太舊，不影響結果）'}）")
        return
    print(f"向量引擎：Python（{info['reason']}）")
    if engine.dialect.name == "postgresql":
        print("  想改用 pgvector：請用 postgres 超級使用者在這個資料庫執行一次  CREATE EXTENSION vector;  再重新執行本指令。")


def main() -> None:
    parser = argparse.ArgumentParser(description="建立資料庫與所有資料表")
    parser.add_argument("--reset", action="store_true", help="先刪除所有資料表再重建（會清空資料）")
    args = parser.parse_args()

    create_database()
    if args.reset:
        answer = input("⚠️ 這會刪除所有資料表與資料，無法復原。確定請輸入 yes：")
        if answer.strip().lower() != "yes":
            print("已取消。")
            return
        drop_all_tables()
    print("資料表：")
    create_tables()
    setup_vector_engine()


if __name__ == "__main__":
    main()
