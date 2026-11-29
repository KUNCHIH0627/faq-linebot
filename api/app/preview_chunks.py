"""預覽一份 Markdown 會被切成什麼樣子：  python -m app.preview_chunks 檔案.md

可選參數：
  --max 800       一段最多幾個字元
  --overlap 200   太長的章節被切開時，相鄰兩段重疊幾個字元
  --min 200       少於這麼多字元的段落會嘗試和相鄰段落合併
  --show 5        畫面上印出前幾段的內容預覽（預設 5）
  --out 報告.md   把「全部」的段落寫成一份報告檔，方便用編輯器慢慢看

這個指令只讀檔、不連資料庫、不呼叫 AI，可以放心亂試參數。
"""
import argparse
import statistics
from pathlib import Path

from .services.chunker import (
    DEFAULT_MAX_CHARS,
    DEFAULT_MIN_CHARS,
    DEFAULT_OVERLAP_CHARS,
    Chunk,
    chunk_markdown,
    content_hash,
)

_BUCKETS = [(0, 100), (100, 200), (200, 400), (400, 600), (600, 800), (800, 10**9)]


def _label(lo: int, hi: int) -> str:
    return f"{lo}以上" if hi >= 10**9 else f"{lo}~{hi - 1}"


def _path(c: Chunk) -> str:
    return " › ".join(c.heading_path) or "（第一個標題之前）"


def _preview(c: Chunk, n: int = 120) -> str:
    return " ".join(c.text.split())[:n]


def summarize(chunks: list[Chunk]) -> list[str]:
    lengths = [c.char_count for c in chunks]
    lines = [
        f"字元數：最短 {min(lengths)} ／ 中位數 {int(statistics.median(lengths))} ／ "
        f"平均 {round(statistics.mean(lengths))} ／ 最長 {max(lengths)}",
        "長度分布：",
    ]
    for lo, hi in _BUCKETS:
        n = sum(1 for x in lengths if lo <= x < hi)
        lines.append(f"  {_label(lo, hi):>8} 字元  {'█' * round(n * 40 / len(lengths)):<40} {n}")
    return lines


def main() -> None:
    ap = argparse.ArgumentParser(description="預覽 Markdown 切段結果（不連資料庫、不呼叫 AI）")
    ap.add_argument("file", help="Markdown 檔案路徑")
    ap.add_argument("--max", type=int, default=DEFAULT_MAX_CHARS, dest="max_chars")
    ap.add_argument("--overlap", type=int, default=DEFAULT_OVERLAP_CHARS, dest="overlap_chars")
    ap.add_argument("--min", type=int, default=DEFAULT_MIN_CHARS, dest="min_chars")
    ap.add_argument("--show", type=int, default=5, help="畫面上印出前幾段的內容預覽")
    ap.add_argument("--out", help="把全部段落寫成報告檔（utf-8）")
    args = ap.parse_args()

    path = Path(args.file)
    if not path.is_file():
        raise SystemExit(f"找不到檔案：{path}")
    try:
        raw = path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        raise SystemExit("這個檔案不是 UTF-8 編碼，請用編輯器另存成 UTF-8 再試一次")
    result = chunk_markdown(
        raw, max_chars=args.max_chars, overlap_chars=args.overlap_chars, min_chars=args.min_chars
    )
    chunks = result.chunks

    header = [
        f"檔案：{path.name}（{len(raw.encode('utf-8')):,} bytes、{len(raw.splitlines()):,} 行）",
        f"設定：max={args.max_chars}  overlap={args.overlap_chars}  min={args.min_chars}",
        f"內容指紋（sha256 前 12 碼）：{content_hash(raw)[:12]}",
    ]
    print("\n".join(header))
    if not chunks:
        print("\n".join(f"警告：{w}" for w in result.warnings))
        return

    short = [c for c in chunks if c.char_count < args.min_chars]
    stats = [
        f"共切成 {len(chunks)} 段（含程式碼 {sum(c.has_code for c in chunks)} 段）",
        *summarize(chunks),
        f"短於 {args.min_chars} 字元（無法再合併）的段落：{len(short)} 段",
    ]
    print("\n".join(stats))
    for c in short:
        print(f"  [{c.index}] {_path(c)}（{c.char_count} 字）")
    print(f"沒有內容、不會產生段落的章節：{len(result.empty_sections)} 個")
    for p in result.empty_sections:
        print("  - " + " › ".join(p))
    for w in result.warnings:
        print(f"警告：{w}")

    print(f"\n── 前 {min(args.show, len(chunks))} 段 ──")
    for c in chunks[: args.show]:
        print(f"[{c.index}] {_path(c)}｜第 {c.start_line}~{c.end_line} 行｜{c.char_count} 字")
        print(f"    {_preview(c)}")

    if args.out:
        out = Path(args.out)
        body = ["# 切段結果報告", "", *[f"- {h}" for h in header], "", "## 統計", ""]
        body += [f"- {s}" for s in stats[:1]] + ["", "```", *stats[1:-1], "```", ""]
        body += ["## 沒有內容的章節", ""] + [f"- {' › '.join(p)}" for p in result.empty_sections] + [""]
        body += ["## 全部段落", ""]
        for c in chunks:
            body += [
                f"### [{c.index}] {_path(c)}",
                f"第 {c.start_line}~{c.end_line} 行｜{c.char_count} 字｜"
                + ("含程式碼" if c.has_code else "純文字")
                + (f"｜anchor：{c.anchor}" if c.anchor else ""),
                "",
                _preview(c, 200),
                "",
            ]
        out.write_text("\n".join(body), encoding="utf-8")
        print(f"\n完整報告已寫入：{out}")


if __name__ == "__main__":
    main()
