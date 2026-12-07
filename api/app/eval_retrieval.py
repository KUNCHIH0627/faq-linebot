"""量測檢索的好壞，並用數字決定門檻：  python -m app.eval_retrieval 題目.csv [--k 10] [--out 結果.csv]

題目 CSV（UTF-8，第一列是欄位名稱）必須有兩欄：
  question   學生可能會問的問題
  expected   正確答案所在的章節：寫標題路徑（或內容）裡的一段文字，大小寫不拘；
             多個可接受的答案用 | 隔開；教材裡「沒有」答案的題目留空（量「該說不知道的時候會不會說」）
可以另外加這三欄（不影響分數，網頁版 /admin/eval 會用來分組統計）：
  type       題目類型，例如 概念、除錯、口語、教材沒有
  week       對應週次，例如 W05
  note       備註，例如「我自己問過」
範例：
  question,expected
  怎麼安裝 FastAPI？,環境安裝
  JOIN 和 LEFT JOIN 差在哪？,JOIN 的用法|關聯查詢
  學校餐廳幾點開？,

題目怎麼來：用「學生遇到問題時的說法」來寫，最好來自自己上課真的卡住的地方；可以先請 LLM 草擬，
但一定要由人逐題確認答案真的在那一段（不要直接拿標題當問題，那樣太容易，數字會偏高）。
建議至少 30 題，其中 5～10 題是教材裡沒有答案的。

量的東西：
  Recall@k   正確章節有沒有出現在前 k 名。@10 比 @3 高很多，才值得加 cross-encoder 重排；差不多就不需要
  MRR        正確章節排第幾名的倒數平均，越接近 1 越好
  Precision@top_k  交給 LLM 的前 top_k 段裡，正確段落佔幾成（Recall 問「有沒有找到」，Precision 問「找到的乾不乾淨」）
  Weighted Score   0.6 × Recall@top_k + 0.4 × Precision@top_k：比較不同切段方式時用來排名的總分
                   （只看 Recall，切越大段一定越容易「剛好包到答案」，所以要同時看 Precision）
  門檻掃描   門檻設多少時：答對幾題、答錯章節幾題、該答卻說找不到幾題、該說不知道卻硬答幾題；並建議一個門檻
這是用「目前的教材與目前的 Gemini 向量」量的，換了教材、切段設定或 embedding 模型之後要重量。
"""
import argparse
import csv
import io
import statistics
from dataclasses import dataclass, field

from . import models  # noqa: F401
from .core import config
from .core.database import SessionLocal, engine
from .models.knowledge import Chunk
from .services import ai, knowledge, vectorstore

BATCH = 50  # Gemini 一次最多算 50 筆

# Weighted Score 的權重：Recall 比較重要（沒找到正確段落，LLM 怎樣都答不好），Precision 次之（雜訊會干擾 LLM）
W_RECALL = 0.6
W_PRECISION = 0.4


def weighted_score(recall: float | None, precision: float | None) -> float | None:
    if recall is None or precision is None:
        return None
    return W_RECALL * recall + W_PRECISION * precision


@dataclass
class Question:
    text: str
    expected: list[str]  # 空 = 教材裡沒有答案
    qtype: str = ""  # 題目類型（選填，只用來分組統計）
    week: str = ""
    note: str = ""


@dataclass
class Result:
    question: Question
    candidates: list[tuple[int, float, bool]]  # (名次從 1 起, cosine 分數, 是不是正確章節)，由高分到低分
    top_section: str  # 第 1 名的章節名稱（給人看）
    chunk_ids: list[int] = field(default_factory=list)  # 和 candidates 同順序：每一名是哪一段（網頁版要存進資料庫）

    @property
    def top_score(self) -> float:
        return self.candidates[0][1] if self.candidates else 0.0

    @property
    def first_hit_rank(self) -> int | None:
        return next((rank for rank, _, ok in self.candidates if ok), None)


@dataclass
class Report:
    total: int
    answerable: int
    unanswerable: int
    recall: dict[int, float | None]  # k → 答得出來的題目裡，前 k 名有正確章節的比例
    mrr: float | None
    precision: float | None  # Precision@top_k：答得出來的題目裡，交給 LLM 的前 top_k 段平均有幾成是正確段落
    sweep: list[dict]  # 每個門檻的統計
    best_threshold: float | None
    best_accuracy: float | None


MAX_QUESTIONS = 500


def parse_questions(text: str) -> list[Question]:
    """把題目 CSV 的「文字內容」解析成題目（命令列讀檔、網頁上傳都用這個）。格式不對就丟 ValueError。"""
    reader = csv.DictReader(io.StringIO(text.lstrip("\ufeff")))
    names = [(h or "").strip().lower() for h in (reader.fieldnames or [])]
    if "question" not in names or "expected" not in names:
        raise ValueError("CSV 第一列要有 question 與 expected 兩個欄位名稱")
    reader.fieldnames = names
    out = []
    for row in reader:
        text_ = (row.get("question") or "").strip()
        if not text_:
            continue
        out.append(
            Question(
                text_,
                [e.strip() for e in (row.get("expected") or "").split("|") if e.strip()],
                qtype=(row.get("type") or "").strip(),
                week=(row.get("week") or "").strip(),
                note=(row.get("note") or "").strip(),
            )
        )
    if not out:
        raise ValueError("CSV 裡沒有任何題目")
    if len(out) > MAX_QUESTIONS:
        raise ValueError(f"題目太多了（{len(out)} 題），一份題庫最多 {MAX_QUESTIONS} 題")
    return out


def load_questions(path: str) -> list[Question]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        return parse_questions(f.read())


def matches_expected(heading_path, text: str | None, expected: list[str]) -> bool:
    """標題路徑或內容裡出現 expected 的任何一段文字（大小寫不拘），這一段就算「正確段落」。"""
    path = " › ".join(heading_path or []).lower()
    body = (text or "").lower()
    return any(e.lower() in path or e.lower() in body for e in expected)


def _is_expected(chunk: Chunk, expected: list[str]) -> bool:
    return matches_expected(chunk.heading_path, chunk.text, expected)


def run(db, provider, questions: list[Question], k: int = 10) -> list[Result]:
    """把每一題丟進和機器人完全相同的檢索（問題轉向量 → 向量庫找前 k 名 → rerank 空位），記下每一名的分數。"""
    results: list[Result] = []
    for start in range(0, len(questions), BATCH):
        batch = questions[start : start + BATCH]
        vectors = provider.embed([q.text for q in batch], "RETRIEVAL_QUERY")
        if len(vectors) != len(batch):
            raise ai.AIError("Gemini 回傳的向量數量不對")
        for q, vec in zip(batch, vectors):
            hits = [knowledge.ChunkHit(cid, s) for cid, s in vectorstore.nearest(db, vec, k)]
            hits = knowledge.rerank(q.text, hits)
            chunks = {c.chunk_id: c for c in db.query(Chunk).filter(Chunk.chunk_id.in_([h.chunk_id for h in hits])).all()}
            cands = [(rank, h.score, _is_expected(chunks[h.chunk_id], q.expected)) for rank, h in enumerate(hits, start=1)]
            top = knowledge.label(chunks[hits[0].chunk_id]) if hits else ""
            results.append(Result(q, cands, top, [h.chunk_id for h in hits]))
    return results


def summarize(results: list[Result], top_k: int = 3, k: int = 10) -> Report:
    """算 Recall@k、MRR，並掃描門檻（0.00～1.00，每 0.01 一格）。

    一題在門檻 t 下的結局：
      答得出來的題目：第 1 名分數 < t → 漏答（機器人說找不到）；≥ t 且正確章節在「過門檻的前 top_k 名」裡 → 答對；否則 → 答錯章節
      教材沒有答案的題目：第 1 名分數 < t → 正確拒答；≥ t → 硬答（還會再交給 LLM，LLM 看了段落若覺得答不出來仍會說不知道）
    準確率 = (答對 + 正確拒答) / 全部題數。建議門檻 = 準確率最高的那些門檻的中位數。"""
    answerable = [r for r in results if r.question.expected]
    unanswerable = [r for r in results if not r.question.expected]

    recall: dict[int, float | None] = {}
    for n in sorted({1, top_k, k}):
        recall[n] = (
            sum(1 for r in answerable if r.first_hit_rank is not None and r.first_hit_rank <= n) / len(answerable)
            if answerable
            else None
        )
    mrr = (
        sum(1 / r.first_hit_rank for r in answerable if r.first_hit_rank is not None) / len(answerable)
        if answerable
        else None
    )
    precision = (
        sum(sum(1 for rank, _, ok in r.candidates if ok and rank <= top_k) / top_k for r in answerable) / len(answerable)
        if answerable
        else None
    )

    sweep = []
    for i in range(0, 101):
        t = i / 100
        right = wrong = missed = forced = rejected = 0
        for r in answerable:
            if r.top_score < t:
                missed += 1
            elif any(ok and rank <= top_k and score >= t for rank, score, ok in r.candidates):
                right += 1
            else:
                wrong += 1
        for r in unanswerable:
            if r.top_score < t:
                rejected += 1
            else:
                forced += 1
        sweep.append(
            {
                "threshold": t, "right": right, "wrong": wrong, "missed": missed, "forced": forced,
                "rejected": rejected, "accuracy": (right + rejected) / len(results) if results else 0.0,
            }
        )
    best_acc = max((s["accuracy"] for s in sweep), default=None)
    ties = [s["threshold"] for s in sweep if s["accuracy"] == best_acc]
    return Report(
        total=len(results), answerable=len(answerable), unanswerable=len(unanswerable), recall=recall, mrr=mrr,
        precision=precision, sweep=sweep, best_threshold=statistics.median_low(ties) if ties else None, best_accuracy=best_acc,
    )


def _pct(x: float | None) -> str:
    return "—" if x is None else f"{x * 100:.0f}%"


def _range(scores: list[float]) -> str:
    if not scores:
        return "（沒有這類題目）"
    return f"最低 {min(scores):.3f}／中位數 {statistics.median(scores):.3f}／最高 {max(scores):.3f}"


def format_report(results: list[Result], report: Report, top_k: int, k: int, current: float) -> str:
    lines = [
        f"題目共 {report.total} 題：教材裡有答案 {report.answerable} 題、沒有答案 {report.unanswerable} 題",
        "",
        "【前幾名有沒有找到正確章節】（只算有答案的題目）",
    ]
    for n, v in report.recall.items():
        lines.append(f"  Recall@{n:<3} {_pct(v)}")
    lines.append(f"  MRR        {'—' if report.mrr is None else f'{report.mrr:.3f}'}")
    lines.append(f"  Precision@{top_k} {'—' if report.precision is None else f'{report.precision:.3f}'}")
    ws = weighted_score(report.recall.get(top_k), report.precision)
    lines.append(f"  Weighted Score（{W_RECALL}×Recall@{top_k} + {W_PRECISION}×Precision@{top_k}） {'—' if ws is None else f'{ws:.3f}'}")
    r_top, r_k = report.recall.get(top_k), report.recall.get(k)
    if r_top is not None and r_k is not None:
        gap = r_k - r_top
        lines.append(
            f"  → Recall@{k} 比 Recall@{top_k} 高 {gap * 100:.0f} 個百分點。"
            + ("差距明顯，值得試試 cross-encoder 重排。" if gap >= 0.10 else "差距不大，不需要重排。")
        )

    hit_scores = [r.top_score for r in results if r.question.expected and r.first_hit_rank == 1]
    miss_scores = [r.top_score for r in results if r.question.expected and r.first_hit_rank != 1]
    none_scores = [r.top_score for r in results if not r.question.expected]
    lines += [
        "",
        "【第 1 名的分數（cosine）】",
        f"  第 1 名就是正確章節的題目：{_range(hit_scores)}",
        f"  正確章節不是第 1 名的題目：{_range(miss_scores)}",
        f"  教材沒有答案的題目：      {_range(none_scores)}",
    ]
    if hit_scores and none_scores:
        lo, hi = min(hit_scores), max(none_scores)
        lines.append(
            f"  → 答得出來題目的最低分 {lo:.3f}，沒答案題目的最高分 {hi:.3f}："
            + ("兩群分得開，門檻設在中間就好。" if lo > hi else "兩群有重疊，單靠門檻分不乾淨（LLM 看過段落後說「不知道」是第二道防線）。")
        )

    scores = [s for r in results for _, s, _ in r.candidates[:1]]
    lo_t = max(0.0, (int(min(scores) * 20) - 1) / 20) if scores else 0.0
    hi_t = min(1.0, (int(max(scores) * 20) + 2) / 20) if scores else 1.0
    lines += [
        "",
        f"【門檻掃描】（機器人的規則：第 1 名 ≥ 門檻才回答；目前設定 CHUNK_THRESHOLD={current:g}）",
        "  門檻   答對  答錯章節  漏答  硬答  正確拒答  準確率",
    ]
    for s in report.sweep:
        t = s["threshold"]
        is_current = abs(t - current) < 0.005
        if is_current or (round(t * 100) % 5 == 0 and lo_t <= t <= hi_t):  # 目前設定的那一列一定要顯示，方便對照
            mark = "  ←目前" if is_current else ""
            lines.append(
                f"  {t:.2f}  {s['right']:>4}  {s['wrong']:>8}  {s['missed']:>4}  {s['forced']:>4}  {s['rejected']:>8}  "
                f"{_pct(s['accuracy']):>6}{mark}"
            )
    if report.best_threshold is not None:
        cur = min(report.sweep, key=lambda s: abs(s["threshold"] - current))
        lines += [
            "",
            f"建議 CHUNK_THRESHOLD ≈ {report.best_threshold:.2f}（這組題目的準確率 {_pct(report.best_accuracy)}；目前設定的準確率 {_pct(cur['accuracy'])}）。",
            "題目太少（< 30 題）、或題目不像真實學生的問法時，這個數字只能參考。",
        ]
    return "\n".join(lines)


def write_csv(path: str, results: list[Result], current: float) -> None:
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["question", "expected", "hit_rank", "top1_score", "top1_section", "answered_at_current_threshold"])
        for r in results:
            w.writerow(
                [
                    r.question.text, "|".join(r.question.expected),
                    r.first_hit_rank or "", f"{r.top_score:.4f}", r.top_section, "yes" if r.top_score >= current else "no",
                ]
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="量測教材檢索的好壞（Recall@k、MRR）並建議門檻")
    parser.add_argument("csv", help="題目檔，欄位：question,expected（教材沒有答案的題目 expected 留空）")
    parser.add_argument("--k", type=int, default=config.chunk_candidates(), help="取前幾名候選（預設同 CHUNK_CANDIDATES）")
    parser.add_argument("--out", help="把每一題的結果另存成 CSV（用 Excel 開）")
    args = parser.parse_args()

    provider = ai.get_provider()
    if not provider:
        raise SystemExit("沒有設定 GEMINI_API_KEY（或 SEARCH_MODE=keyword）：要用真的 Gemini 向量才量得出有意義的數字。")
    try:
        questions = load_questions(args.csv)
    except (OSError, ValueError) as e:
        raise SystemExit(f"題目檔讀取失敗：{e}")
    try:
        vectorstore.ensure_schema(engine)
    except RuntimeError as e:
        raise SystemExit(f"失敗：{e}")

    db = SessionLocal()
    try:
        if not knowledge.has_embeddings(db):
            raise SystemExit("還沒有教材的向量：先到後台「知識庫」上傳教材（或執行 python -m app.embed）。")
        top_k, current = config.chunk_top_k(), config.chunk_threshold()
        results = run(db, provider, questions, k=args.k)
        report = summarize(results, top_k=top_k, k=args.k)
        print(format_report(results, report, top_k, args.k, current))
        if args.out:
            write_csv(args.out, results, current)
            print(f"\n每一題的結果已寫入 {args.out}")
    except ai.AIError as e:
        raise SystemExit(f"失敗：{e}")
    finally:
        db.close()


if __name__ == "__main__":
    main()
