"""實驗（benchmark）：存題庫、用題庫跑分、把每次的成績存起來互相比較。

跑分的計算本身沿用 app/eval_retrieval.py（命令列版也是用它）：
  run()        每一題丟進和機器人完全相同的檢索，記下前 k 名
  summarize()  算 Recall@k、MRR、Precision@top_k、門檻掃描
「切段沙盒」（換一種切法跑分、不動正式知識庫）在 services/sandbox.py，成績也存成這裡的 eval_run。
這個檔案只負責「讀寫資料庫」和「整理成網頁要的格式」，不重算一套分數，
所以網頁版和命令列版用同一份題庫、同樣的設定，數字一定一樣。
"""
import csv
import io
import logging
import time

from sqlalchemy import func
from sqlalchemy.orm import Session

from .. import eval_retrieval as ev
from ..core import config
from ..models.evaluation import EvalQuestion, EvalResult, EvalRun, EvalSet
from ..models.knowledge import Chunk, Document
from . import knowledge, vectorstore

logger = logging.getLogger("evaluation")

MAX_CSV_BYTES = 1024 * 1024
UNANSWERABLE_TYPE = "（教材沒有答案）"


class EvalError(Exception):
    """給使用者看的錯誤訊息，status 是要回的 HTTP 狀態碼。"""

    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.message = message
        self.status = status


# ───────────────────────── 題庫 ─────────────────────────


def create_set(db: Session, *, name: str, raw: bytes, filename: str | None = None) -> EvalSet:
    """上傳一份題庫。同名的題庫不能重複（要改題目請另存新名稱，舊的分數才比較得下去）。"""
    name = (name or "").strip()
    if not name:
        raise EvalError("請幫題庫取一個名稱，例如 web_benchmark_v1", 422)
    if len(name) > 100:
        raise EvalError("題庫名稱最多 100 個字", 422)
    if len(raw) > MAX_CSV_BYTES:
        raise EvalError(f"檔案太大了（上限 {MAX_CSV_BYTES // 1024} KB）", 413)
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise EvalError("檔案不是 UTF-8 編碼。用 Excel 存檔時請選「CSV UTF-8（逗號分隔）」", 422)
    try:
        questions = ev.parse_questions(text)
    except ValueError as e:
        raise EvalError(str(e), 422)
    if db.query(EvalSet).filter(EvalSet.name == name).first():
        raise EvalError(f"已經有叫「{name}」的題庫了。題庫建好後不建議修改，請用新名稱（例如加上 _v2）", 409)

    s = EvalSet(name=name, source_filename=(filename or "")[:200] or None)
    s.questions = [
        EvalQuestion(
            position=i, question=q.text, expected=q.expected,
            qtype=q.qtype[:30] or None, week=q.week[:30] or None, note=q.note or None,
        )
        for i, q in enumerate(questions, start=1)
    ]
    db.add(s)
    db.commit()
    db.refresh(s)
    return s


def get_set(db: Session, set_id: int) -> EvalSet:
    s = db.get(EvalSet, set_id)
    if not s:
        raise EvalError("找不到這份題庫", 404)
    return s


def set_json(db: Session, s: EvalSet) -> dict:
    n_questions = db.query(func.count(EvalQuestion.question_id)).filter(EvalQuestion.set_id == s.set_id).scalar()
    n_unanswerable = sum(1 for q in s.questions if not q.expected)
    n_runs = db.query(func.count(EvalRun.run_id)).filter(EvalRun.set_id == s.set_id).scalar()
    return {
        "set_id": s.set_id,
        "name": s.name,
        "source_filename": s.source_filename,
        "created_at": s.created_at.isoformat() if s.created_at else None,
        "questions": n_questions,
        "unanswerable": n_unanswerable,
        "runs": n_runs,
    }


def list_sets(db: Session) -> list[dict]:
    return [set_json(db, s) for s in db.query(EvalSet).order_by(EvalSet.set_id.desc()).all()]


def questions_json(s: EvalSet) -> list[dict]:
    return [
        {
            "question_id": q.question_id, "position": q.position, "question": q.question, "expected": q.expected,
            "type": q.qtype, "week": q.week, "note": q.note,
        }
        for q in s.questions
    ]


def delete_set(db: Session, set_id: int) -> None:
    db.delete(get_set(db, set_id))
    db.commit()


# ───────────────────────── 跑分 ─────────────────────────


def _documents_snapshot(db: Session) -> list[dict]:
    """跑分當下有哪些教材、各自用什麼參數切段、啟用中的段落有幾段。"""
    counts = dict(
        db.query(Chunk.document_id, func.count(Chunk.chunk_id))
        .filter(Chunk.is_active.is_(True))
        .group_by(Chunk.document_id)
        .all()
    )
    return [
        {"document_id": d.document_id, "filename": d.filename, "chunk_params": d.chunk_params, "chunks": counts.get(d.document_id, 0)}
        for d in db.query(Document).order_by(Document.document_id).all()
    ]


def run_set(db: Session, provider, set_id: int, note: str | None = None) -> EvalRun:
    """用題庫跑一次分，連同當時的設定一起存起來。失敗會丟 EvalError（或 ai.AIError，由呼叫端處理）。"""
    s = get_set(db, set_id)
    if provider is None:
        raise EvalError("沒有可用的向量模型（沒設定 GEMINI_API_KEY，也沒有設定 EMBEDDING_PROVIDER=local），量不出有意義的數字", 400)
    if not knowledge.has_embeddings(db):
        raise EvalError("還沒有教材的向量：先到「知識庫」上傳教材並算好向量", 409)
    qrows = list(s.questions)
    if not qrows:
        raise EvalError("這份題庫沒有題目", 422)

    k, top_k, threshold = config.chunk_candidates(), config.chunk_top_k(), config.chunk_threshold()
    questions = [ev.Question(q.question, list(q.expected or [])) for q in qrows]
    t0 = time.perf_counter()
    results = ev.run(db, provider, questions, k=k)
    report = ev.summarize(results, top_k=top_k, k=k)
    elapsed = time.perf_counter() - t0

    info = vectorstore.info()
    labels = _labels(db, {cid for r in results for cid in r.chunk_ids[:1]})
    run = save_run(
        db, s, qrows, results, report,
        note=note,
        embed_model=config.embed_model_label(),
        embed_dim=config.embed_dim(),
        vector_backend=info.get("backend"),
        k=k, top_k=top_k, threshold=threshold,
        documents=_documents_snapshot(db),
        elapsed=elapsed,
        top_labels=[(labels.get(r.chunk_ids[0]) if r.chunk_ids else None) for r in results],
        candidate_extra=[[{"chunk_id": cid} for cid in r.chunk_ids] for r in results],
        top_chunk_ids=[r.chunk_ids[0] if r.chunk_ids else None for r in results],
    )
    logger.info("題庫「%s」跑分完成：%d 題，%.1f 秒", s.name, report.total, elapsed)
    return run


def save_run(
    db: Session,
    s: EvalSet,
    qrows: list[EvalQuestion],
    results: list,
    report,
    *,
    note: str | None,
    embed_model: str | None,
    embed_dim: int | None,
    vector_backend: str | None,
    k: int,
    top_k: int,
    threshold: float,
    documents: list[dict],
    elapsed: float,
    top_labels: list[str | None],
    candidate_extra: list[list[dict]],
    top_chunk_ids: list[int | None],
) -> EvalRun:
    """把一次跑分（成績＋當時的設定＋每題結果）存進資料庫。一般跑分和切段沙盒共用。

    candidate_extra：每一題、每一名額外要記的東西（一般跑分記 chunk_id；沙盒沒有正式段落，記段落名稱和行號）。"""
    current = min(report.sweep, key=lambda r: abs(r["threshold"] - threshold)) if report.sweep else None
    run = EvalRun(
        set_id=s.set_id,
        note=(note or "").strip()[:200] or None,
        embed_model=embed_model,
        embed_dim=embed_dim,
        vector_backend=vector_backend,
        k=k,
        top_k=top_k,
        threshold=threshold,
        documents=documents,
        total=report.total,
        answerable=report.answerable,
        unanswerable=report.unanswerable,
        recall_at_1=report.recall.get(1),
        recall_at_top_k=report.recall.get(top_k),
        recall_at_k=report.recall.get(k),
        mrr=report.mrr,
        accuracy_at_threshold=current["accuracy"] if current else None,
        best_threshold=report.best_threshold,
        best_accuracy=report.best_accuracy,
        sweep=report.sweep,
        elapsed_seconds=round(elapsed, 2),
    )
    run.results = [
        EvalResult(
            question_id=q.question_id,
            first_hit_rank=r.first_hit_rank,
            top_score=round(r.top_score, 4),
            top_chunk_id=top_id,
            top_label=(label or r.top_section or "（沒有任何段落）")[:300],
            candidates=[
                {"rank": rank, "score": round(score, 4), "ok": ok, **(extra[i] if i < len(extra) else {})}
                for i, (rank, score, ok) in enumerate(r.candidates)
            ],
        )
        for q, r, label, extra, top_id in zip(qrows, results, top_labels, candidate_extra, top_chunk_ids)
    ]
    db.add(run)
    db.commit()
    db.refresh(run)
    return run


def _labels(db: Session, chunk_ids: set[int]) -> dict[int, str]:
    if not chunk_ids:
        return {}
    return {c.chunk_id: knowledge.label(c)[:300] for c in db.query(Chunk).filter(Chunk.chunk_id.in_(chunk_ids)).all()}


def get_run(db: Session, run_id: int) -> EvalRun:
    r = db.get(EvalRun, run_id)
    if not r:
        raise EvalError("找不到這次跑分", 404)
    return r


def delete_run(db: Session, run_id: int) -> None:
    db.delete(get_run(db, run_id))
    db.commit()


# ───────────────────────── 整理成網頁要的格式 ─────────────────────────


def _precision(r: EvalRun) -> float | None:
    """Precision@top_k：從存好的每題前 k 名重新算（不另外存欄位，所以以前的跑分也看得到這個數字）。"""
    items = [res for res in r.results if res.question is not None and res.question.expected]
    if not items or not r.top_k:
        return None
    return sum(sum(1 for c in res.candidates if c.get("ok") and c.get("rank", 99) <= r.top_k) / r.top_k for res in items) / len(items)


def is_sandbox(r: EvalRun) -> bool:
    return (r.vector_backend or "").startswith("sandbox")


def chunking_label(documents: list[dict] | None) -> str:
    """這次跑分的切法，例如「800/200」。各份教材切法不同時寫「混合」。"""
    params = {(d.get("chunk_params") or {}).get("max_chars", "?") for d in documents or []}
    overlaps = {(d.get("chunk_params") or {}).get("overlap_chars", "?") for d in documents or []}
    if len(params) == 1 and len(overlaps) == 1:
        return f"{next(iter(params))}/{next(iter(overlaps))}"
    return "混合" if documents else "—"


def run_summary(r: EvalRun) -> dict:
    precision = _precision(r)
    backend = r.vector_backend or ""
    return {
        "run_id": r.run_id,
        "set_id": r.set_id,
        "set_name": r.eval_set.name if r.eval_set else None,
        "created_at": r.created_at.isoformat() if r.created_at else None,
        "note": r.note,
        "settings": {
            "embed_model": r.embed_model, "embed_dim": r.embed_dim, "vector_backend": r.vector_backend,
            "k": r.k, "top_k": r.top_k, "threshold": r.threshold, "documents": r.documents,
        },
        "total": r.total, "answerable": r.answerable, "unanswerable": r.unanswerable,
        "recall_at_1": r.recall_at_1, "recall_at_top_k": r.recall_at_top_k, "recall_at_k": r.recall_at_k,
        "mrr": r.mrr,
        "precision_at_top_k": precision,
        "weighted_score": ev.weighted_score(r.recall_at_top_k, precision),
        "sandbox": is_sandbox(r),
        "match": "lines" if backend == "sandbox-lines" else "text",
        "chunking": chunking_label(r.documents),
        "chunks": sum(int(d.get("chunks") or 0) for d in r.documents or []),
        "accuracy_at_threshold": r.accuracy_at_threshold,
        "best_threshold": r.best_threshold, "best_accuracy": r.best_accuracy,
        "elapsed_seconds": r.elapsed_seconds,
    }


def list_runs(db: Session, set_id: int | None = None) -> list[dict]:
    q = db.query(EvalRun)
    if set_id is not None:
        q = q.filter(EvalRun.set_id == set_id)
    return [run_summary(r) for r in q.order_by(EvalRun.run_id.desc()).all()]


def _outcome(res: EvalResult, q: EvalQuestion, top_k: int, threshold: float) -> str:
    """用當時的門檻，這題機器人會怎麼回：right 答對、wrong 答錯章節、missed 漏答、forced 硬答、rejected 正確拒答。
    判斷方式和 eval_retrieval.summarize 的門檻掃描完全一樣。"""
    if q.expected:
        if res.top_score < threshold:
            return "missed"
        ok = any(c["ok"] and c["rank"] <= top_k and c["score"] >= threshold for c in res.candidates)
        return "right" if ok else "wrong"
    return "rejected" if res.top_score < threshold else "forced"


def _by_type(rows: list[dict], top_k: int) -> list[dict]:
    """依題目類型分組：每一類有幾題、正確段落進前 1／前 top_k 名的比例、照當時門檻的準確率。"""
    groups: dict[str, list[dict]] = {}
    for row in rows:
        key = row["type"] or (UNANSWERABLE_TYPE if not row["expected"] else "（未分類）")
        groups.setdefault(key, []).append(row)
    out = []
    for key, items in groups.items():
        answerable = [x for x in items if x["expected"]]
        out.append(
            {
                "type": key,
                "count": len(items),
                "answerable": len(answerable),
                "recall_at_1": (sum(1 for x in answerable if x["hit_rank"] == 1) / len(answerable)) if answerable else None,
                "recall_at_top_k": (
                    sum(1 for x in answerable if x["hit_rank"] is not None and x["hit_rank"] <= top_k) / len(answerable)
                ) if answerable else None,
                "accuracy": sum(1 for x in items if x["outcome"] in ("right", "rejected")) / len(items),
            }
        )
    out.sort(key=lambda g: (-g["count"], g["type"]))
    return out


def run_detail(db: Session, run_id: int) -> dict:
    r = get_run(db, run_id)
    qmap = {q.question_id: q for q in db.query(EvalQuestion).filter(EvalQuestion.set_id == r.set_id).all()}
    rows = []
    for res in r.results:
        q = qmap.get(res.question_id)
        if q is None:
            continue
        rows.append(
            {
                "question_id": q.question_id, "position": q.position, "question": q.question, "expected": q.expected,
                "type": q.qtype, "week": q.week, "note": q.note,
                "hit_rank": res.first_hit_rank, "top_score": res.top_score, "top_label": res.top_label,
                "outcome": _outcome(res, q, r.top_k, r.threshold),
            }
        )
    rows.sort(key=lambda x: x["position"])
    return {**run_summary(r), "sweep": r.sweep, "by_type": _by_type(rows, r.top_k), "questions": rows}


OUTCOME_TEXT = {"right": "答對", "wrong": "答錯章節", "missed": "漏答", "forced": "硬答", "rejected": "正確拒答"}


def run_csv(db: Session, run_id: int) -> str:
    """某次跑分的每題結果，給 Excel 開（UTF-8 BOM，中文不會亂碼）。"""
    d = run_detail(db, run_id)
    buf = io.StringIO()
    buf.write("﻿")
    w = csv.writer(buf)
    w.writerow(["position", "question", "expected", "type", "week", "hit_rank", "top1_score", "top1_section", "outcome"])
    for x in d["questions"]:
        w.writerow(
            [
                x["position"], x["question"], "|".join(x["expected"]), x["type"] or "", x["week"] or "",
                x["hit_rank"] or "", f"{x['top_score']:.4f}", x["top_label"], OUTCOME_TEXT[x["outcome"]],
            ]
        )
    return buf.getvalue()
