"""實驗（benchmark）API（都需要 ADMIN_TOKEN）：上傳題庫、跑分、看每次的成績。

流程（後台「實驗」頁面 /admin/eval 就是照這個順序呼叫）：
  1. POST /eval/sets?name=web_benchmark_v1&filename=xxx.csv   body 直接放 CSV 內容 → 存成一份題庫
  2. POST /eval/sets/{set_id}/runs   {"note": "基準線"}           → 用這份題庫跑一次分，成績和當時的設定一起存起來
  3. GET  /eval/runs?set_id=...                                  → 歷次跑分，拿來比較
  4. GET  /eval/runs/{run_id}                                    → 某一次的每題結果、依題目類型分組的成績
切段沙盒（換切法跑分，不動正式知識庫，見 services/sandbox.py）：
  5. POST /eval/sets/{set_id}/sandbox  {"configs":[{"max_chars":800,"overlap_chars":200}], "match":"lines"}
                                                                 → 在背景依序跑每一組切法，回傳工作編號
  6. GET  /eval/sandbox/jobs/{job_id}                            → 進度；跑完的每一組都會出現在歷次比較

上傳和知識庫一樣用「檔案內容直接當 request body」，不需要多裝 python-multipart。
"""
from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import Response
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from ..core.database import get_db
from ..core.security import require_admin
from ..services import ai, evaluation, sandbox

router = APIRouter(prefix="/eval", tags=["eval"])
admin = Depends(require_admin)


class RunRequest(BaseModel):
    note: str | None = Field(None, max_length=200, description="這次改了什麼，例如「chunk max=500」")


class ChunkConfig(BaseModel):
    max_chars: int = Field(..., ge=100, le=5000, description="一段最多幾個字")
    overlap_chars: int = Field(..., ge=0, le=2500, description="長章節被切開時，相鄰兩段重疊幾個字（要小於段落大小的一半）")


class SandboxRequest(BaseModel):
    configs: list[ChunkConfig] = Field(..., min_length=1, max_length=sandbox.MAX_CONFIGS)
    match: str = Field("lines", description="lines：用題目 note 裡的行號判斷正確段落；text：用 expected 的文字判斷")
    min_chars: int | None = Field(None, ge=0, le=5000, description="小於這個字數的段落會和相鄰段合併；不填＝目前設定，但不超過段落大小的 1/4")
    note: str | None = Field(None, max_length=150)


def _http(e: evaluation.EvalError) -> HTTPException:
    return HTTPException(status_code=e.status, detail=e.message)


# ───────────────────────── 題庫 ─────────────────────────


@router.get("/sets", dependencies=[admin])
def list_sets(db: Session = Depends(get_db)):
    return evaluation.list_sets(db)


@router.post("/sets", status_code=201, dependencies=[admin])
async def upload_set(
    request: Request,
    name: str = Query(..., min_length=1, max_length=100, description="題庫名稱，例如 web_benchmark_v1"),
    filename: str | None = Query(None, max_length=200, description="原始檔名（只用來顯示）"),
    db: Session = Depends(get_db),
):
    """body 直接放 CSV 的內容（UTF-8）。欄位：question、expected（必填），type、week、note（選填）。"""
    limit = evaluation.MAX_CSV_BYTES
    body = bytearray()
    async for part in request.stream():
        body.extend(part)
        if len(body) > limit:
            raise HTTPException(status_code=413, detail=f"檔案太大了（上限 {limit // 1024} KB）")
    try:
        s = await run_in_threadpool(evaluation.create_set, db, name=name, raw=bytes(body), filename=filename)
    except evaluation.EvalError as e:
        raise _http(e)
    return evaluation.set_json(db, s)


@router.get("/sets/{set_id}", dependencies=[admin])
def get_set(set_id: int, db: Session = Depends(get_db)):
    try:
        s = evaluation.get_set(db, set_id)
    except evaluation.EvalError as e:
        raise _http(e)
    return {**evaluation.set_json(db, s), "items": evaluation.questions_json(s)}


@router.delete("/sets/{set_id}", status_code=204, dependencies=[admin])
def delete_set(set_id: int, db: Session = Depends(get_db)):
    """連同這份題庫的所有跑分紀錄一起刪除。"""
    try:
        evaluation.delete_set(db, set_id)
    except evaluation.EvalError as e:
        raise _http(e)


# ───────────────────────── 跑分 ─────────────────────────


@router.post("/sets/{set_id}/runs", status_code=201, dependencies=[admin])
async def run_set(set_id: int, data: RunRequest | None = None, db: Session = Depends(get_db)):
    """用這份題庫跑一次分（每一題都走和機器人一模一樣的檢索）。題目多、或用 Gemini 算向量時要等幾秒到幾十秒。"""
    try:
        run = await run_in_threadpool(evaluation.run_set, db, ai.get_provider(), set_id, data.note if data else None)
    except evaluation.EvalError as e:
        raise _http(e)
    except ai.AIError as e:  # 含向量庫的錯誤（例如向量維度和目前設定不一致）
        raise HTTPException(status_code=502, detail=f"跑分失敗：{e}")
    return evaluation.run_detail(db, run.run_id)


# ───────────────────────── 切段沙盒 ─────────────────────────


@router.post("/sets/{set_id}/sandbox", status_code=202, dependencies=[admin])
def start_sandbox(set_id: int, data: SandboxRequest, db: Session = Depends(get_db)):
    """排好幾組切法，在背景依序跑（正式知識庫不會被改動）。回傳工作編號，之後用 GET /eval/sandbox/jobs/{job_id} 看進度。"""
    try:
        job = sandbox.start(
            db, ai.get_provider(), set_id, [c.model_dump() for c in data.configs],
            match=data.match, note=data.note, min_chars=data.min_chars,
        )
    except evaluation.EvalError as e:
        raise _http(e)
    return job.to_json()


@router.get("/sandbox/jobs/latest", dependencies=[admin])
def latest_sandbox_job():
    """最近一個沙盒工作（網頁重新整理後，用來接回進度）。沒有就回傳 null。"""
    job = sandbox.latest_job()
    return job.to_json() if job else None


@router.get("/sandbox/jobs/{job_id}", dependencies=[admin])
def get_sandbox_job(job_id: int):
    try:
        return sandbox.get_job(job_id).to_json()
    except evaluation.EvalError as e:
        raise _http(e)


@router.post("/sandbox/jobs/{job_id}/cancel", dependencies=[admin])
def cancel_sandbox_job(job_id: int):
    """取消：目前這一批向量算完就停，已經跑完的組別成績會保留。"""
    try:
        return sandbox.cancel_job(job_id).to_json()
    except evaluation.EvalError as e:
        raise _http(e)


@router.get("/runs", dependencies=[admin])
def list_runs(set_id: int | None = Query(None, description="只列出某份題庫的跑分"), db: Session = Depends(get_db)):
    return evaluation.list_runs(db, set_id)


@router.get("/runs/{run_id}", dependencies=[admin])
def get_run(run_id: int, db: Session = Depends(get_db)):
    try:
        return evaluation.run_detail(db, run_id)
    except evaluation.EvalError as e:
        raise _http(e)


@router.get("/runs/{run_id}/csv", dependencies=[admin])
def get_run_csv(run_id: int, db: Session = Depends(get_db)):
    """每一題的結果存成 CSV（用 Excel 開）。"""
    try:
        text = evaluation.run_csv(db, run_id)
    except evaluation.EvalError as e:
        raise _http(e)
    return Response(
        text.encode("utf-8"),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="eval_run_{run_id}.csv"'},
    )


@router.delete("/runs/{run_id}", status_code=204, dependencies=[admin])
def delete_run(run_id: int, db: Session = Depends(get_db)):
    try:
        evaluation.delete_run(db, run_id)
    except evaluation.EvalError as e:
        raise _http(e)
