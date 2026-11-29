"""量測檢索的好壞（app.eval_retrieval）。假的 Gemini 向量只看字面重疊，所以題目都寫成和教材字面有重疊。"""
import csv
import sys

import pytest

from app import eval_retrieval as ev
from app.services import ai

from .kbsupport import add_document, kb, provider, small_chunks  # noqa: F401  fixtures

QUESTIONS = [
    ev.Question("JOIN 是什麼", ["JOIN"]),
    ev.Question("怎麼安裝 FastAPI", ["環境安裝"]),
    ev.Question("作業怎麼繳交", ["作業繳交"]),
    ev.Question("學校餐廳幾點開", []),  # 教材裡沒有答案
]


def run_cli(monkeypatch, *argv):
    monkeypatch.setattr(sys, "argv", ["eval_retrieval", *argv])
    ev.main()


# ───────────────────────── 題目檔 ─────────────────────────


def test_load_questions_handles_bom_blank_lines_spaces_and_alternatives(tmp_path):
    p = tmp_path / "q.csv"
    p.write_text("﻿question, expected\nJOIN 是什麼,JOIN 的用法|關聯查詢\n\n學校餐廳幾點開,\n", encoding="utf-8")
    assert [(q.text, q.expected) for q in ev.load_questions(str(p))] == [
        ("JOIN 是什麼", ["JOIN 的用法", "關聯查詢"]),
        ("學校餐廳幾點開", []),
    ]


@pytest.mark.parametrize("content", ["foo,bar\n1,2\n", "question,expected\n", ""])
def test_load_questions_rejects_bad_files(tmp_path, content):
    p = tmp_path / "q.csv"
    p.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError):
        ev.load_questions(str(p))


# ───────────────────────── 檢索結果與指標 ─────────────────────────


def test_run_records_every_candidate_and_finds_the_expected_section(db, kb, provider):
    results = ev.run(db, provider, QUESTIONS)
    assert [r.first_hit_rank for r in results] == [1, 1, 1, None]
    assert results[0].top_section.endswith("2.1 JOIN 的用法")
    assert all(len(r.candidates) == 4 for r in results)  # 教材只有 4 段，候選就是全部
    assert results[0].candidates[0][2] is True and results[0].candidates[1][2] is False
    # 問題是用 RETRIEVAL_QUERY 轉向量，而且 4 題一次送出（不是一題一次呼叫）
    assert [c[1:2] for c in provider.calls if c[0] == "embed"] == [("RETRIEVAL_QUERY",)]


def test_summary_metrics_and_a_threshold_that_separates_answerable_from_unanswerable(db, kb, provider):
    results = ev.run(db, provider, QUESTIONS)
    report = ev.summarize(results)
    assert (report.total, report.answerable, report.unanswerable) == (4, 3, 1)
    assert report.recall == {1: 1.0, 3: 1.0, 10: 1.0} and report.mrr == 1.0
    lowest_correct = min(r.top_score for r in results[:3])
    no_answer = results[3].top_score
    assert no_answer < lowest_correct  # 假向量下兩群分得開
    assert report.best_accuracy == 1.0
    assert no_answer < report.best_threshold <= lowest_correct


def test_threshold_sweep_counts_every_outcome(db, kb, provider):
    sweep = ev.summarize(ev.run(db, provider, QUESTIONS)).sweep
    assert len(sweep) == 101 and sweep[0]["threshold"] == 0.0 and sweep[100]["threshold"] == 1.0
    low, high = sweep[0], sweep[100]
    # 門檻 0：每題都會回答 → 3 題答對、沒答案的那題被硬答
    assert (low["right"], low["forced"], low["missed"], low["rejected"], low["accuracy"]) == (3, 1, 0, 0, 0.75)
    # 門檻 1：什麼都不回答 → 3 題漏答、沒答案的那題正確拒答
    assert (high["right"], high["forced"], high["missed"], high["rejected"], high["accuracy"]) == (0, 0, 3, 1, 0.25)


def test_a_wrong_section_is_counted_as_wrong_not_missed(db, kb, provider):
    wrong_expectation = [ev.Question("JOIN 是什麼", ["作業繳交"])]  # 機器人找的是 JOIN 那段，但題目說答案在作業那段
    results = ev.run(db, provider, wrong_expectation)
    assert results[0].first_hit_rank in (2, 3, 4)
    t = int(results[0].top_score * 100) / 100  # 剛好讓第 1 名過門檻
    row = ev.summarize(results).sweep[round(t * 100)]
    assert (row["wrong"], row["missed"], row["right"]) == (1, 0, 0)


def test_only_unanswerable_or_only_answerable_questions_do_not_crash(db, kb, provider):
    none_answerable = ev.summarize(ev.run(db, provider, QUESTIONS[3:]))
    assert none_answerable.recall == {1: None, 3: None, 10: None} and none_answerable.mrr is None
    assert none_answerable.best_threshold is not None
    all_answerable = ev.summarize(ev.run(db, provider, QUESTIONS[:3]))
    assert all_answerable.recall[1] == 1.0 and all_answerable.best_accuracy == 1.0


def test_expected_text_can_match_the_body_or_any_one_of_the_alternatives(db, kb, provider):
    qs = [ev.Question("作業怎麼繳交", ["Moodle"]), ev.Question("JOIN 是什麼", ["不存在的章節", "JOIN 的用法"])]
    assert [r.first_hit_rank for r in ev.run(db, provider, qs)] == [1, 1]  # 內文有 Moodle；兩個可接受答案中有一個對就算對


def test_report_text_has_the_numbers_and_marks_the_current_threshold(db, kb, provider):
    results = ev.run(db, provider, QUESTIONS)
    text = ev.format_report(results, ev.summarize(results), top_k=3, k=10, current=0.25)
    for must in ("Recall@1", "Recall@3", "Recall@10", "MRR", "門檻掃描", "←目前", "建議 CHUNK_THRESHOLD", "兩群分得開"):
        assert must in text
    assert "不需要重排" in text  # Recall@10 和 Recall@3 一樣高


# ───────────────────────── 命令列 ─────────────────────────


def test_cli_prints_the_report_and_writes_a_per_question_csv(db, kb, provider, tmp_path, monkeypatch, capsys):
    q = tmp_path / "q.csv"
    q.write_text("question,expected\nJOIN 是什麼,JOIN\n學校餐廳幾點開,\n", encoding="utf-8")
    out = tmp_path / "out.csv"
    run_cli(monkeypatch, str(q), "--out", str(out))
    text = capsys.readouterr().out
    assert "Recall@10" in text and "門檻掃描" in text and "建議 CHUNK_THRESHOLD" in text
    rows = list(csv.DictReader(out.open(encoding="utf-8-sig")))
    assert rows[0]["hit_rank"] == "1" and rows[1]["hit_rank"] == ""
    assert (rows[0]["answered_at_current_threshold"], rows[1]["answered_at_current_threshold"]) == ("yes", "no")


def test_cli_needs_a_gemini_key(tmp_path, monkeypatch):
    monkeypatch.setattr(ai, "get_provider", lambda: None)
    with pytest.raises(SystemExit, match="GEMINI_API_KEY"):
        run_cli(monkeypatch, str(tmp_path / "q.csv"))


def test_cli_needs_embedded_chunks(db, small_chunks, provider, tmp_path, monkeypatch):
    add_document(db)  # 上傳了但還沒算向量
    q = tmp_path / "q.csv"
    q.write_text("question,expected\nJOIN 是什麼,JOIN\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="還沒有教材的向量"):
        run_cli(monkeypatch, str(q))


def test_cli_reports_a_bad_question_file_and_gemini_failure_without_a_traceback(db, kb, provider, tmp_path, monkeypatch):
    with pytest.raises(SystemExit, match="題目檔讀取失敗"):
        run_cli(monkeypatch, str(tmp_path / "missing.csv"))
    q = tmp_path / "q.csv"
    q.write_text("question,expected\nJOIN 是什麼,JOIN\n", encoding="utf-8")
    provider.fail_embed = True
    with pytest.raises(SystemExit, match="失敗"):
        run_cli(monkeypatch, str(q))
