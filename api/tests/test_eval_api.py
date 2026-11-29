"""網頁版實驗（/api/eval、/admin/eval）：上傳題庫、跑分、存成績、比較。假的 Gemini 向量只看字面重疊。"""
from pathlib import Path

from app import eval_retrieval as ev
from app.models.evaluation import EvalQuestion, EvalResult, EvalRun, EvalSet
from app.services import ai

from .kbsupport import add_document, embed_all, kb, provider, small_chunks  # noqa: F401  fixtures

CSV = (
    "question,expected,type,week,note\n"
    "JOIN 是什麼,JOIN 的用法,概念,W03,\n"
    "怎麼安裝 FastAPI,環境安裝,怎麼做,W03,我自己問過\n"
    "作業怎麼繳交,作業繳交,怎麼做,W03,\n"
    "學校餐廳幾點開,,教材沒有,,\n"
)


def upload(client, csv: str = CSV, name: str = "v1"):
    return client.post(f"/api/eval/sets?name={name}&filename=q.csv", content=csv.encode("utf-8"), headers={"Content-Type": "text/csv"})


# ───────────────────────── 題庫 ─────────────────────────


def test_upload_a_question_set_keeps_order_types_and_unanswerable_questions(client, db):
    r = upload(client)
    assert r.status_code == 201
    d = r.json()
    assert (d["name"], d["questions"], d["unanswerable"], d["runs"]) == ("v1", 4, 1, 0)
    items = client.get(f"/api/eval/sets/{d['set_id']}").json()["items"]
    assert [q["position"] for q in items] == [1, 2, 3, 4]
    assert items[0]["expected"] == ["JOIN 的用法"] and items[0]["type"] == "概念" and items[0]["week"] == "W03"
    assert items[1]["note"] == "我自己問過"
    assert items[3]["expected"] == []
    assert client.get("/api/eval/sets").json()[0]["set_id"] == d["set_id"]


def test_upload_accepts_excel_bom_and_only_the_two_required_columns(client):
    r = upload(client, "﻿question,expected\nJOIN 是什麼,JOIN\n", name="bom")
    assert r.status_code == 201 and r.json()["questions"] == 1


def test_bad_csv_duplicate_name_and_wrong_encoding_are_rejected_with_a_message(client):
    r = upload(client, "q,a\nJOIN,JOIN\n", name="bad")
    assert r.status_code == 422 and "question" in r.json()["detail"]
    assert upload(client, "question,expected\n", name="empty").status_code == 422
    assert upload(client).status_code == 201
    r = upload(client)
    assert r.status_code == 409 and "v2" in r.json()["detail"]
    r = client.post("/api/eval/sets?name=big5", content="question,expected\n作業,作業\n".encode("big5"))
    assert r.status_code == 422 and "UTF-8" in r.json()["detail"]


def test_eval_api_needs_the_admin_token(anon_client):
    assert anon_client.get("/api/eval/sets").status_code == 401
    assert anon_client.post("/api/eval/sets?name=x", content=b"question,expected\na,b\n").status_code == 401
    assert anon_client.get("/api/eval/runs").status_code == 401


# ───────────────────────── 跑分 ─────────────────────────


def test_run_saves_scores_settings_and_one_result_per_question(client, db, kb, provider):
    set_id = upload(client).json()["set_id"]
    r = client.post(f"/api/eval/sets/{set_id}/runs", json={"note": "基準線"})
    assert r.status_code == 201
    d = r.json()
    assert d["note"] == "基準線" and d["set_name"] == "v1"
    assert (d["total"], d["answerable"], d["unanswerable"]) == (4, 3, 1)
    assert d["recall_at_1"] == 1.0 and d["recall_at_top_k"] == 1.0 and d["mrr"] == 1.0
    assert d["best_threshold"] is not None and d["best_accuracy"] == 1.0
    # 當時的設定一起存下來
    st = d["settings"]
    assert st["threshold"] == 0.25 and st["top_k"] == 3 and st["k"] == 10 and st["vector_backend"] == "python"
    assert st["documents"][0]["filename"] == "w03.md" and st["documents"][0]["chunks"] == 4
    assert st["documents"][0]["chunk_params"]["max_chars"] == 150
    # 每一題的結果
    qs = d["questions"]
    assert [q["position"] for q in qs] == [1, 2, 3, 4]
    assert [q["hit_rank"] for q in qs] == [1, 1, 1, None]
    assert qs[0]["top_label"] == "W03 資料庫與環境 › 2.1 JOIN 的用法"
    assert len(d["sweep"]) == 101
    assert db.query(EvalRun).count() == 1 and db.query(EvalResult).count() == 4


def test_web_and_command_line_give_the_same_numbers(client, db, kb, provider):
    set_id = upload(client).json()["set_id"]
    d = client.post(f"/api/eval/sets/{set_id}/runs").json()
    report = ev.summarize(ev.run(db, provider, ev.parse_questions(CSV)))
    assert d["recall_at_1"] == report.recall[1] and d["mrr"] == report.mrr
    assert d["best_threshold"] == report.best_threshold and d["best_accuracy"] == report.best_accuracy


def test_outcome_per_question_and_grouping_by_type(client, db, kb, provider, monkeypatch):
    set_id = upload(client).json()["set_id"]
    monkeypatch.setenv("CHUNK_THRESHOLD", "0")  # 門檻 0：每題都會回答 → 沒答案的那題變成「硬答」
    d = client.post(f"/api/eval/sets/{set_id}/runs").json()
    assert [q["outcome"] for q in d["questions"]] == ["right", "right", "right", "forced"]
    assert d["accuracy_at_threshold"] == 0.75
    groups = {g["type"]: g for g in d["by_type"]}
    assert groups["怎麼做"]["count"] == 2 and groups["怎麼做"]["recall_at_1"] == 1.0
    assert groups["教材沒有"]["answerable"] == 0 and groups["教材沒有"]["recall_at_1"] is None
    assert groups["教材沒有"]["accuracy"] == 0.0

    monkeypatch.setenv("CHUNK_THRESHOLD", "1")  # 門檻 1：什麼都不回答
    d = client.post(f"/api/eval/sets/{set_id}/runs").json()
    assert [q["outcome"] for q in d["questions"]] == ["missed", "missed", "missed", "rejected"]


def test_wrong_expectation_counts_as_wrong_section(client, db, kb, provider, monkeypatch):
    monkeypatch.setenv("CHUNK_TOP_K", "1")
    monkeypatch.setenv("CHUNK_THRESHOLD", "0")
    set_id = upload(client, "question,expected\nJOIN 是什麼,作業繳交\n", name="wrong").json()["set_id"]
    q = client.post(f"/api/eval/sets/{set_id}/runs").json()["questions"][0]
    assert q["hit_rank"] in (2, 3, 4) and q["outcome"] == "wrong"


def test_runs_are_listed_newest_first_and_can_be_compared(client, db, kb, provider):
    set_id = upload(client).json()["set_id"]
    a = client.post(f"/api/eval/sets/{set_id}/runs", json={"note": "A"}).json()
    b = client.post(f"/api/eval/sets/{set_id}/runs", json={"note": "B"}).json()
    runs = client.get(f"/api/eval/runs?set_id={set_id}").json()
    assert [r["run_id"] for r in runs] == [b["run_id"], a["run_id"]]
    assert "questions" not in runs[0]  # 比較表不用每題的細節
    assert client.get(f"/api/eval/runs/{a['run_id']}").json()["note"] == "A"
    assert client.get("/api/eval/sets").json()[0]["runs"] == 2


def test_csv_download_has_one_row_per_question(client, db, kb, provider):
    set_id = upload(client).json()["set_id"]
    run_id = client.post(f"/api/eval/sets/{set_id}/runs").json()["run_id"]
    r = client.get(f"/api/eval/runs/{run_id}/csv")
    assert r.status_code == 200 and "text/csv" in r.headers["content-type"]
    text = r.content.decode("utf-8-sig")
    lines = text.strip().splitlines()
    assert lines[0].startswith("position,question,expected") and len(lines) == 5
    assert "JOIN 是什麼" in lines[1]


def test_old_results_stay_readable_after_the_material_is_re_uploaded(client, db, kb, provider):
    set_id = upload(client).json()["set_id"]
    run_id = client.post(f"/api/eval/sets/{set_id}/runs").json()["run_id"]
    assert client.delete(f"/api/documents/{kb.document_id}").status_code == 204  # 教材刪掉：舊段落不見了
    d = client.get(f"/api/eval/runs/{run_id}").json()
    assert d["questions"][0]["top_label"] == "W03 資料庫與環境 › 2.1 JOIN 的用法"  # 名稱有存文字快照
    db.expire_all()
    assert db.query(EvalResult).filter(EvalResult.top_chunk_id.isnot(None)).count() == 0


def test_run_needs_vectors_and_an_embedding_provider(client, db, small_chunks, provider, monkeypatch):
    set_id = upload(client).json()["set_id"]
    add_document(db)  # 上傳了，但還沒算向量
    r = client.post(f"/api/eval/sets/{set_id}/runs")
    assert r.status_code == 409 and "向量" in r.json()["detail"]
    embed_all(db, provider)
    monkeypatch.setattr(ai, "get_provider", lambda: None)
    r = client.post(f"/api/eval/sets/{set_id}/runs")
    assert r.status_code == 400 and "向量模型" in r.json()["detail"]
    assert db.query(EvalRun).count() == 0


def test_embedding_failure_returns_502_and_saves_nothing(client, db, kb, provider):
    set_id = upload(client).json()["set_id"]
    provider.fail_embed = True
    r = client.post(f"/api/eval/sets/{set_id}/runs")
    assert r.status_code == 502 and "跑分失敗" in r.json()["detail"]
    assert db.query(EvalRun).count() == 0


def test_missing_set_or_run_is_404(client):
    assert client.get("/api/eval/sets/999").status_code == 404
    assert client.post("/api/eval/sets/999/runs").status_code == 404
    assert client.get("/api/eval/runs/999").status_code == 404
    assert client.get("/api/eval/runs/999/csv").status_code == 404
    assert client.delete("/api/eval/runs/999").status_code == 404


def test_deleting_a_run_or_a_whole_set(client, db, kb, provider):
    set_id = upload(client).json()["set_id"]
    a = client.post(f"/api/eval/sets/{set_id}/runs").json()["run_id"]
    client.post(f"/api/eval/sets/{set_id}/runs")
    assert client.delete(f"/api/eval/runs/{a}").status_code == 204
    assert len(client.get(f"/api/eval/runs?set_id={set_id}").json()) == 1
    assert client.delete(f"/api/eval/sets/{set_id}").status_code == 204  # 題庫刪掉：題目、跑分、結果全部一起刪
    db.expire_all()
    assert db.query(EvalSet).count() == db.query(EvalQuestion).count() == db.query(EvalRun).count() == 0
    assert db.query(EvalResult).count() == 0


# ───────────────────────── 頁面 ─────────────────────────


def test_eval_page_is_served_and_linked_from_the_other_admin_pages(anon_client):
    r = anon_client.get("/admin/eval")
    assert r.status_code == 200 and 'const BASE = "";' in r.text and "__BASE__" not in r.text
    assert "Content-Security-Policy" in r.headers
    static = Path(__file__).parent.parent / "app" / "static"
    assert "/admin/eval" in (static / "admin.html").read_text(encoding="utf-8")
    assert "/admin/eval" in (static / "kb.html").read_text(encoding="utf-8")


def test_eval_page_uses_no_innerhtml():
    """題目內容會顯示在這個頁面，一律用 textContent，避免被塞入可執行的程式碼。"""
    html = (Path(__file__).parent.parent / "app" / "static" / "eval.html").read_text(encoding="utf-8")
    assert "innerHTML" not in html and "outerHTML" not in html and "insertAdjacentHTML" not in html


def test_command_line_reads_the_optional_columns_too(tmp_path):
    q = tmp_path / "q.csv"
    q.write_text("﻿Question,Expected,Type\nJOIN 是什麼,JOIN,概念\n學校餐廳幾點開,,教材沒有\n", encoding="utf-8")
    qs = ev.load_questions(str(q))
    assert [(x.text, x.expected, x.qtype) for x in qs] == [("JOIN 是什麼", ["JOIN"], "概念"), ("學校餐廳幾點開", [], "教材沒有")]
