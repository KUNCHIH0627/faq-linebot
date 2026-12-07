"""Precision@top_k、Weighted Score，以及切段沙盒（換切法跑分、不動正式知識庫）。"""
import time

import pytest

from app import eval_retrieval as ev
from app.models.evaluation import EvalRun
from app.models.knowledge import Chunk
from app.services import ai, sandbox

from .kbsupport import kb, provider, small_chunks  # noqa: F401  fixtures
from .test_eval_api import CSV, upload

# 範例教材在 150/0/0 切法下的行號：安裝 L3-11、JOIN L13-15、正規化 L17-19、作業 L21-23
CSV_LINES = (
    "question,expected,type,week,note\n"
    "JOIN 是什麼,JOIN 的用法,概念,W03,w03.md L13-15\n"
    "怎麼安裝 FastAPI,環境安裝,怎麼做,W03,w03.md L3-11；我自己問過\n"
    "作業怎麼繳交,作業繳交,怎麼做,W03,w03.md L21-23\n"
    "學校餐廳幾點開,,教材沒有,,\n"
)


@pytest.fixture(autouse=True)
def fresh_jobs():
    sandbox._reset_for_tests()
    yield
    sandbox._reset_for_tests()


def wait(client, job_id: int, timeout: float = 20) -> dict:
    end = time.time() + timeout
    while time.time() < end:
        j = client.get(f"/api/eval/sandbox/jobs/{job_id}").json()
        if j["status"] not in ("queued", "running"):
            return j
        time.sleep(0.05)
    raise AssertionError("沙盒工作沒有在時間內跑完")


# ───────────────────────── Precision／Weighted Score ─────────────────────────


def test_precision_counts_correct_sections_among_the_top_k():
    q = ev.Question("x", ["a"])
    results = [
        ev.Result(q, [(1, 0.9, True), (2, 0.8, True), (3, 0.7, False), (4, 0.6, True)], ""),  # 前 3 名有 2 段對 → 2/3
        ev.Result(q, [(1, 0.9, False), (2, 0.8, False), (3, 0.7, False)], ""),  # 0/3
        ev.Result(ev.Question("y", []), [(1, 0.9, False)], ""),  # 沒有答案的題目不算
    ]
    r = ev.summarize(results, top_k=3, k=10)
    assert r.precision == pytest.approx((2 / 3 + 0) / 2)
    assert r.recall[3] == 0.5
    assert ev.weighted_score(r.recall[3], r.precision) == pytest.approx(0.6 * 0.5 + 0.4 * (1 / 3))
    assert ev.weighted_score(None, 0.5) is None


def test_runs_report_precision_and_weighted_score(client, db, kb, provider):
    set_id = upload(client).json()["set_id"]
    d = client.post(f"/api/eval/sets/{set_id}/runs").json()
    # 4 段裡每題只有 1 段是對的，而且都排第 1 → Precision@3 = 1/3
    assert d["precision_at_top_k"] == pytest.approx(1 / 3)
    assert d["weighted_score"] == pytest.approx(0.6 * 1.0 + 0.4 / 3)
    assert d["sandbox"] is False and d["chunking"] == "150/0" and d["chunks"] == 4
    listed = client.get(f"/api/eval/runs?set_id={set_id}").json()[0]
    assert listed["precision_at_top_k"] == pytest.approx(1 / 3)


# ───────────────────────── 行號 ─────────────────────────


def test_line_ranges_are_read_from_the_note():
    assert sandbox.parse_line_ranges("web.md L1115-1153, L1227-1245；你的題目") == [
        ("web.md", 1115, 1153), ("web.md", 1227, 1245)]
    assert sandbox.parse_line_ranges("Web.MD L20–10 和 psql.md L5-6") == [("web.md", 10, 20), ("psql.md", 5, 6)]
    assert sandbox.parse_line_ranges("我自己問過") == []
    assert sandbox.parse_line_ranges(None) == []


def test_min_chars_defaults_to_the_setting_but_at_most_a_quarter_of_the_size(monkeypatch):
    monkeypatch.setenv("CHUNK_MIN_CHARS", "200")
    assert sandbox.resolve_params(800, 200)["min_chars"] == 200
    assert sandbox.resolve_params(200, 0)["min_chars"] == 50
    assert sandbox.resolve_params(400, 50, min_chars=10)["min_chars"] == 10
    with pytest.raises(sandbox.SandboxError):
        sandbox.resolve_params(200, 100)  # 重疊要小於段落大小的一半


# ───────────────────────── 沙盒 ─────────────────────────


def test_sandbox_runs_each_config_and_never_touches_the_real_knowledge_base(client, db, kb, provider):
    before = [(c.chunk_id, c.text, c.embedding is not None) for c in db.query(Chunk).order_by(Chunk.chunk_id)]
    set_id = upload(client, CSV_LINES, name="lines").json()["set_id"]
    r = client.post(f"/api/eval/sets/{set_id}/sandbox", json={
        "configs": [{"max_chars": 150, "overlap_chars": 0}, {"max_chars": 800, "overlap_chars": 0}],
        "match": "lines", "min_chars": 0, "note": "第一次"})
    assert r.status_code == 202
    j = wait(client, r.json()["job_id"])
    assert j["status"] == "done" and j["count"] == 2 and len(j["run_ids"]) == 2

    runs = {x["chunking"]: x for x in client.get(f"/api/eval/runs?set_id={set_id}").json()}
    small, big = runs["150/0"], runs["800/0"]
    assert small["sandbox"] and small["match"] == "lines" and small["note"] == "沙盒 150/0｜第一次"
    assert small["chunks"] == 4 and big["chunks"] == 1
    assert small["recall_at_1"] == 1.0
    # 整份教材併成一大段：一定「包到」答案（Recall 100%），但前 3 名只有 1 段 → Precision 低
    assert big["recall_at_1"] == 1.0 and big["precision_at_top_k"] == pytest.approx(1 / 3)
    detail = client.get(f"/api/eval/runs/{small['run_id']}").json()
    assert detail["questions"][0]["top_label"] == "W03 資料庫與環境 › 2.1 JOIN 的用法"
    stored = db.get(EvalRun, small["run_id"]).results[0].candidates[0]
    assert stored["where"] == "w03.md L13-15" and stored["ok"] is True

    db.expire_all()
    after = [(c.chunk_id, c.text, c.embedding is not None) for c in db.query(Chunk).order_by(Chunk.chunk_id)]
    assert after == before  # 正式段落一筆都沒變


def test_text_matching_works_like_a_normal_run(client, db, kb, provider):
    set_id = upload(client).json()["set_id"]  # note 沒有行號
    r = client.post(f"/api/eval/sets/{set_id}/sandbox",
                    json={"configs": [{"max_chars": 150, "overlap_chars": 0}], "match": "text", "min_chars": 0})
    assert r.status_code == 202
    j = wait(client, r.json()["job_id"])
    run = client.get(f"/api/eval/runs/{j['run_ids'][0]}").json()
    normal = client.post(f"/api/eval/sets/{set_id}/runs").json()
    assert run["match"] == "text" and run["recall_at_1"] == normal["recall_at_1"] == 1.0
    assert run["precision_at_top_k"] == pytest.approx(normal["precision_at_top_k"])


def test_line_matching_needs_line_numbers_in_every_answerable_question(client, db, kb, provider):
    set_id = upload(client).json()["set_id"]
    r = client.post(f"/api/eval/sets/{set_id}/sandbox", json={"configs": [{"max_chars": 150, "overlap_chars": 0}]})
    assert r.status_code == 422 and "行號" in r.json()["detail"] and "1, 2, 3" in r.json()["detail"]


def test_bad_requests_are_rejected_before_anything_runs(client, db, kb, provider, monkeypatch):
    set_id = upload(client, CSV_LINES, name="lines").json()["set_id"]
    url = f"/api/eval/sets/{set_id}/sandbox"
    r = client.post(url, json={"configs": [{"max_chars": 200, "overlap_chars": 100}]})
    assert r.status_code == 422 and "200/100" in r.json()["detail"]
    assert client.post(url, json={"configs": []}).status_code == 422
    assert client.post(url, json={"configs": [{"max_chars": 150, "overlap_chars": 0}], "match": "x"}).status_code == 422
    assert client.post("/api/eval/sets/999/sandbox", json={"configs": [{"max_chars": 150, "overlap_chars": 0}]}).status_code == 404
    monkeypatch.setattr(ai, "get_provider", lambda: None)
    assert client.post(url, json={"configs": [{"max_chars": 150, "overlap_chars": 0}]}).status_code == 400
    assert client.get("/api/eval/sandbox/jobs/latest").json() is None
    assert db.query(EvalRun).count() == 0


def test_only_one_sandbox_at_a_time_and_it_can_be_cancelled(client, db, kb, provider):
    set_id = upload(client, CSV_LINES, name="lines").json()["set_id"]
    # 手動放一個「進行中」的工作，代表前一個還沒跑完
    busy = sandbox.Job(job_id=99, set_id=set_id, set_name="lines", configs=[], match="lines", note=None, status="running")
    sandbox._jobs[99] = busy
    r = client.post(f"/api/eval/sets/{set_id}/sandbox", json={"configs": [{"max_chars": 150, "overlap_chars": 0}]})
    assert r.status_code == 409 and "#99" in r.json()["detail"]
    c = client.post("/api/eval/sandbox/jobs/99/cancel").json()
    assert busy.cancel is True and "取消" in c["stage"]
    assert client.get("/api/eval/sandbox/jobs/latest").json()["job_id"] == 99


def test_cancelled_job_keeps_finished_configs_and_stops(db, kb, provider):
    s_id = None
    from app.services import evaluation

    s_id = evaluation.create_set(db, name="lines", raw=CSV_LINES.encode()).set_id
    real_embed = provider.embed
    seen = {"n": 0}

    def embed(texts, task):
        seen["n"] += 1
        if seen["n"] == 3:  # 第 1 組跑完（教材 1 批 + 題目 1 批）後，第 2 組一開始就取消
            sandbox.latest_job().cancel = True
        return real_embed(texts, task)

    provider.embed = embed
    job = sandbox.start(db, provider, s_id, [{"max_chars": 150, "overlap_chars": 0}, {"max_chars": 400, "overlap_chars": 0}],
                        min_chars=0, background=False)
    assert job.status == "cancelled" and len(job.run_ids) == 1


def test_embedding_failure_marks_the_job_as_failed(client, db, kb, provider):
    set_id = upload(client, CSV_LINES, name="lines").json()["set_id"]
    provider.fail_embed = True
    r = client.post(f"/api/eval/sets/{set_id}/sandbox", json={"configs": [{"max_chars": 150, "overlap_chars": 0}], "min_chars": 0})
    j = wait(client, r.json()["job_id"])
    assert j["status"] == "error" and "算向量失敗" in j["error"]
    assert db.query(EvalRun).count() == 0


def test_sandbox_api_needs_the_admin_token(anon_client):
    assert anon_client.post("/api/eval/sets/1/sandbox", json={"configs": []}).status_code == 401
    assert anon_client.get("/api/eval/sandbox/jobs/latest").status_code == 401
    assert anon_client.get("/api/eval/sandbox/jobs/1").status_code == 401
    assert anon_client.post("/api/eval/sandbox/jobs/1/cancel").status_code == 401
