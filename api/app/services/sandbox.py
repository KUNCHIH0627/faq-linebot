"""切段沙盒：換一種切段方式（段落大小／重疊），重新切一份「暫時的」教材、算向量、跑題庫，量出這種切法的分數。

為什麼要沙盒：正式知識庫的切法一改，LINE 上同學拿到的答案也跟著變。沙盒只在記憶體裡切、算、比，
跑完只留下成績（存成一次 eval_run，和一般跑分放在同一張歷次比較表），正式的 document／chunk 一筆都不動。

流程（每一組切法）：
  每份教材的原文（document.raw_text）→ 用指定參數重新切段 → 每段算向量（和正式上傳用同一個模型）
  → 每一題算向量 → 和每一段算 cosine，取前 k 名 → 判斷哪幾名是正確段落 → Recall、MRR、Precision、門檻掃描

和一般跑分的差別（比較切法時，基準線也要用沙盒跑，大家在同樣的條件下比）：
  - 教材用原文重新切，不看正式段落的「停用」設定
  - 相似度在 Python 裡逐段算（精確），不走 pgvector 的 HNSW 索引（近似）

判斷「正確段落」有兩種方式：
  text   和一般跑分一樣：段落的標題路徑或內容出現 expected 的文字。切得很小時，那段文字可能剛好被切成兩半而對不到
  lines  用行號：題目 note 欄寫答案在原文的哪幾行（例如「web.md L1115-1153, L1227-1245」），段落涵蓋的行號
         和答案有重疊就算對。不管怎麼切，原文的行號都不會變，所以比較不同切法時比較公平（建議用這個）

一次可以排好幾組切法，在背景依序執行（向量要算一陣子，不能讓網頁一直等著）；畫面每隔一下來問進度。
同一時間只跑一個沙盒，避免和 LINE 上同學的提問搶 CPU。
"""
import logging
import re
import threading
import time
from dataclasses import dataclass, field

from sqlalchemy.orm import Session

from .. import eval_retrieval as ev
from ..core import config
from ..core.database import SessionLocal
from ..models.evaluation import EvalQuestion, EvalSet
from ..models.knowledge import Document
from . import evaluation, knowledge
from .ai import AIError
from .chunker import chunk_markdown

logger = logging.getLogger("sandbox")

MAX_CONFIGS = 12
MATCH_MODES = ("lines", "text")
# 一次送去算向量的段數。本機模型算的時候會鎖住模型，批次小一點，LINE 上的提問才插得進來
EMBED_BATCH_LOCAL = 8
EMBED_BATCH_REMOTE = 50

# 「web.md L1115-1153, L1227-1245」：檔名後面接一個或多個行號範圍
_FILE_RANGES = re.compile(r"([^\s;；,，、()（）]+\.(?:md|markdown|txt))((?:\s*[,，、]?\s*L\d+\s*[-–~]\s*\d+)+)", re.IGNORECASE)
_RANGE = re.compile(r"L(\d+)\s*[-–~]\s*(\d+)", re.IGNORECASE)


class SandboxError(evaluation.EvalError):
    """給使用者看的錯誤訊息（沿用 EvalError，API 層處理方式一樣）。"""


def parse_line_ranges(note: str | None) -> list[tuple[str, int, int]]:
    """從題目的 note 讀出答案在原文的位置：[(檔名小寫, 起始行, 結束行), ...]。沒寫就是空清單。"""
    out = []
    for m in _FILE_RANGES.finditer(note or ""):
        name = m.group(1).lower()
        for a, b in _RANGE.findall(m.group(2)):
            lo, hi = sorted((int(a), int(b)))
            out.append((name, lo, hi))
    return out


@dataclass
class Piece:
    """沙盒裡的一段（不存進資料庫）。"""

    filename: str
    heading_path: tuple[str, ...]
    text: str
    start_line: int
    end_line: int

    def label(self, depth: int = 3) -> str:
        return " › ".join(self.heading_path[-depth:]) if self.heading_path else self.filename

    def where(self) -> str:
        return f"{self.filename} L{self.start_line}-{self.end_line}"


def resolve_params(max_chars: int, overlap_chars: int, min_chars: int | None = None) -> dict:
    """一組切法的完整參數。min_chars 沒指定時用目前的設定，但不超過段落大小的 1/4
    （否則 200 字的切法，min=200 就不合法了；而且合併門檻太大，小段落都會被併掉）。"""
    if min_chars is None:
        min_chars = min(config.chunk_min_chars(), max_chars // 4)
    params = {"max_chars": int(max_chars), "overlap_chars": int(overlap_chars), "min_chars": int(min_chars)}
    try:
        chunk_markdown("# t\n\nx", **params)  # 只用來檢查參數合不合法
    except ValueError as e:
        raise SandboxError(f"切法 {max_chars}/{overlap_chars} 不合法：{e}", 422) from e
    return params


def build_pieces(db: Session, params: dict) -> list[Piece]:
    """把每份教材的原文用指定參數重新切段（不存進資料庫）。"""
    pieces = []
    for doc in db.query(Document).order_by(Document.document_id).all():
        for c in chunk_markdown(doc.raw_text, **params).chunks:
            pieces.append(Piece(doc.filename, tuple(c.heading_path), c.text, c.start_line, c.end_line))
    return pieces


def _is_ok(piece: Piece, q: EvalQuestion, match: str, ranges: list[tuple[str, int, int]]) -> bool:
    if not q.expected:
        return False
    if match == "lines":
        name = piece.filename.lower()
        return any(f == name and lo <= piece.end_line and piece.start_line <= hi for f, lo, hi in ranges)
    return ev.matches_expected(piece.heading_path, piece.text, list(q.expected))


def _dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _unit(v: list[float]) -> list[float]:
    n = sum(x * x for x in v) ** 0.5 or 1.0
    return [x / n for x in v]


@dataclass
class Job:
    job_id: int
    set_id: int
    set_name: str
    configs: list[dict]
    match: str
    note: str | None
    status: str = "queued"  # queued → running → done／error／cancelled
    stage: str = "排隊中"
    index: int = 0  # 正在跑第幾組（從 0 算）
    done: int = 0  # 這一組已經算好幾段向量
    total: int = 0  # 這一組共有幾段
    run_ids: list[int] = field(default_factory=list)
    error: str | None = None
    cancel: bool = False
    started_at: float = field(default_factory=time.time)
    finished_at: float | None = None

    def to_json(self) -> dict:
        return {
            "job_id": self.job_id, "set_id": self.set_id, "set_name": self.set_name, "configs": self.configs,
            "match": self.match, "status": self.status, "stage": self.stage, "index": self.index,
            "count": len(self.configs), "done": self.done, "total": self.total, "run_ids": self.run_ids,
            "error": self.error, "elapsed_seconds": round((self.finished_at or time.time()) - self.started_at, 1),
        }


_lock = threading.Lock()
_jobs: dict[int, Job] = {}
_next_id = 1


def get_job(job_id: int) -> Job:
    job = _jobs.get(job_id)
    if not job:
        raise SandboxError("找不到這個沙盒工作（伺服器重新啟動過的話，進行中的工作會消失）", 404)
    return job


def latest_job() -> Job | None:
    return _jobs[max(_jobs)] if _jobs else None


def cancel_job(job_id: int) -> Job:
    job = get_job(job_id)
    if job.status in ("queued", "running"):
        job.cancel = True
        job.stage = "取消中（目前這一批算完就停）"
    return job


def start(db: Session, provider, set_id: int, configs: list[dict], match: str = "lines", note: str | None = None,
          min_chars: int | None = None, background: bool = True) -> Job:
    """檢查參數後開始一個沙盒工作。background=False 時直接在這裡跑完（測試、命令列用）。"""
    global _next_id
    s = db.get(EvalSet, set_id)
    if not s:
        raise SandboxError("找不到這份題庫", 404)
    if provider is None:
        raise SandboxError("沒有可用的向量模型（沒設定 GEMINI_API_KEY，也沒有設定 EMBEDDING_PROVIDER=local）", 400)
    if match not in MATCH_MODES:
        raise SandboxError("判斷方式只能是 lines（行號）或 text（標題文字）", 422)
    if not configs:
        raise SandboxError("請至少選一組切法", 422)
    if len(configs) > MAX_CONFIGS:
        raise SandboxError(f"一次最多 {MAX_CONFIGS} 組切法", 422)
    qrows = list(s.questions)
    if not qrows:
        raise SandboxError("這份題庫沒有題目", 422)
    if not db.query(Document.document_id).first():
        raise SandboxError("知識庫裡還沒有教材：先到「知識庫」上傳", 409)
    if match == "lines":
        missing = [q.position for q in qrows if q.expected and not parse_line_ranges(q.note)]
        if missing:
            raise SandboxError(
                "用「行號」判斷時，每一題有答案的題目都要在 note 寫答案的行號（例如 web.md L1115-1153）。"
                f"這幾題沒有：第 {', '.join(map(str, missing[:15]))}{' 等' if len(missing) > 15 else ''} 題。"
                "或改用「標題文字」判斷。",
                422,
            )
    resolved, seen = [], set()
    for c in configs:
        p = resolve_params(int(c["max_chars"]), int(c["overlap_chars"]), min_chars)
        key = (p["max_chars"], p["overlap_chars"], p["min_chars"])
        if key not in seen:
            seen.add(key)
            resolved.append(p)

    with _lock:
        running = [j for j in _jobs.values() if j.status in ("queued", "running")]
        if running:
            raise SandboxError(f"已經有一個沙盒工作在跑了（#{running[0].job_id}），請等它跑完或先取消", 409)
        job = Job(job_id=_next_id, set_id=s.set_id, set_name=s.name, configs=resolved, match=match,
                  note=(note or "").strip()[:150] or None)
        _next_id += 1
        _jobs[job.job_id] = job
    if background:
        threading.Thread(target=_work, args=(job, provider), name=f"sandbox-{job.job_id}", daemon=True).start()
    else:
        _work(job, provider)
    return job


def _work(job: Job, provider) -> None:
    db = SessionLocal()
    job.status = "running"
    try:
        for i, params in enumerate(job.configs):
            if job.cancel:
                break
            job.index, job.done, job.total = i, 0, 0
            run = run_config(db, provider, job, params)
            if run is not None:
                job.run_ids.append(run.run_id)
        job.status = "cancelled" if job.cancel else "done"
        job.stage = "已取消" if job.cancel else "全部完成"
    except evaluation.EvalError as e:
        job.status, job.error, job.stage = "error", e.message, "失敗"
    except AIError as e:
        job.status, job.error, job.stage = "error", f"算向量失敗：{e}", "失敗"
    except Exception as e:  # noqa: BLE001  背景工作不能把錯誤吞掉，要讓畫面看得到
        logger.exception("沙盒工作 #%d 失敗", job.job_id)
        job.status, job.error, job.stage = "error", f"{type(e).__name__}：{e}", "失敗"
    finally:
        job.finished_at = time.time()
        db.close()


def _embed(provider, texts: list[str], task: str, job: Job | None, counted: bool) -> list[list[float]]:
    batch = EMBED_BATCH_LOCAL if getattr(provider, "local_embed", False) or not hasattr(provider, "api_key") else EMBED_BATCH_REMOTE
    out: list[list[float]] = []
    for i in range(0, len(texts), batch):
        if job is not None and job.cancel:
            return []
        part = texts[i : i + batch]
        vecs = provider.embed(part, task)
        if len(vecs) != len(part):
            raise AIError("回傳的向量數量不對")
        out.extend(_unit(v) for v in vecs)
        if job is not None and counted:
            job.done = len(out)
    return out


def run_config(db: Session, provider, job: Job, params: dict):
    """用一組切法跑完整份題庫，存成一次跑分並回傳（被取消時回傳 None）。"""
    t0 = time.perf_counter()
    label = f"{params['max_chars']}/{params['overlap_chars']}"
    s = db.get(EvalSet, job.set_id)
    if s is None:
        raise SandboxError("題庫在跑的途中被刪掉了", 404)
    qrows = list(s.questions)

    job.stage = f"切段（{label}）"
    pieces = build_pieces(db, params)
    if not pieces:
        raise SandboxError("用這組參數切不出任何段落", 422)
    job.total = len(pieces)

    job.stage = f"算教材向量（{label}）"
    doc_vecs = _embed(provider, [knowledge.embedding_input(p.heading_path, p.text) for p in pieces],
                      "RETRIEVAL_DOCUMENT", job, counted=True)
    if job.cancel:
        return None
    job.stage = f"算題目向量、比對（{label}）"
    q_vecs = _embed(provider, [q.question for q in qrows], "RETRIEVAL_QUERY", job, counted=False)
    if job.cancel:
        return None

    k, top_k, threshold = config.chunk_candidates(), config.chunk_top_k(), config.chunk_threshold()
    results, labels, extras = [], [], []
    for q, qv in zip(qrows, q_vecs):
        ranges = parse_line_ranges(q.note) if job.match == "lines" else []
        scored = sorted(((_dot(qv, dv), i) for i, dv in enumerate(doc_vecs)), key=lambda x: (-x[0], x[1]))[:k]
        top = [pieces[i] for _, i in scored]
        cands = [(rank, score, _is_ok(p, q, job.match, ranges)) for rank, ((score, _), p) in enumerate(zip(scored, top), start=1)]
        results.append(ev.Result(ev.Question(q.question, list(q.expected or [])), cands, top[0].label() if top else ""))
        labels.append(top[0].label()[:300] if top else None)
        extras.append([{"label": p.label()[:200], "where": p.where()} for p in top])
    report = ev.summarize(results, top_k=top_k, k=k)

    counts: dict[str, int] = {}
    for p in pieces:
        counts[p.filename] = counts.get(p.filename, 0) + 1
    documents = [
        {"document_id": d.document_id, "filename": d.filename, "chunk_params": params, "chunks": counts.get(d.filename, 0)}
        for d in db.query(Document).order_by(Document.document_id).all()
    ]
    note = f"沙盒 {label}" + (f"｜{job.note}" if job.note else "")
    run = evaluation.save_run(
        db, s, qrows, results, report,
        note=note,
        embed_model=config.embed_model_label(),
        embed_dim=config.embed_dim(),
        vector_backend=f"sandbox-{job.match}",
        k=k, top_k=top_k, threshold=threshold,
        documents=documents,
        elapsed=time.perf_counter() - t0,
        top_labels=labels,
        candidate_extra=extras,
        top_chunk_ids=[None] * len(results),
    )
    logger.info("沙盒 %s：%d 段、%d 題，%.1f 秒", label, len(pieces), len(qrows), time.perf_counter() - t0)
    return run


def _reset_for_tests() -> None:
    global _next_id
    with _lock:
        _jobs.clear()
        _next_id = 1
