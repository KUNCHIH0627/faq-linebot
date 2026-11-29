"""切段程式（services/chunker.py）的測試：不連資料庫、不呼叫 AI。"""
import re

import pytest

from app.services.chunker import chunk_markdown, content_hash


def txt(tag: str, n: int = 500) -> str:
    """產生 n 個字元的單行文字，每一句都帶著 tag，方便在結果裡認出來源。"""
    s = f"{tag}。"
    return (s * (n // len(s) + 1))[:n]


# ───────────────────────── 標題與路徑 ─────────────────────────


def test_heading_path_and_anchor_for_nested_sections():
    md = f"# W01 {{#Env}}\n\n{txt('甲')}\n\n## 1.1 安裝\n\n{txt('乙')}\n"
    r = chunk_markdown(md, min_chars=0)
    assert [c.heading_path for c in r.chunks] == [("W01",), ("W01", "1.1 安裝")]
    assert [c.anchor for c in r.chunks] == ["Env", "Env"]  # {#Env} 不會留在標題文字裡
    assert r.chunks[1].title == "1.1 安裝"


def test_skipping_a_heading_level_still_nests_correctly():
    md = f"# A\n\n{txt('甲', 600)}\n\n### C\n\n{txt('丙', 600)}\n"
    r = chunk_markdown(md, min_chars=0)
    assert [c.heading_path for c in r.chunks] == [("A",), ("A", "C")]


def test_whole_section_that_fits_is_one_chunk_with_subheadings_kept_inline():
    r = chunk_markdown("# A\n\n短內容。\n\n## B\n\n更多短內容。\n")
    assert len(r.chunks) == 1
    c = r.chunks[0]
    assert c.heading_path == ("A",)
    assert "## B" in c.text and "更多短內容" in c.text


def test_text_before_first_heading_has_empty_path():
    r = chunk_markdown("前言一段話。\n\n# A\n\n內容。\n", min_chars=0)
    assert r.chunks[0].heading_path == ()
    assert r.chunks[1].heading_path == ("A",)


def test_hashtag_and_seven_hashes_are_not_headings():
    r = chunk_markdown("# T\n\n#hashtag 不是標題\n\n####### 七個也不是\n")
    assert len(r.chunks) == 1 and r.chunks[0].heading_path == ("T",)
    assert "#hashtag" in r.chunks[0].text and "####### 七個" in r.chunks[0].text


# ───────────────────────── 程式碼區塊 ─────────────────────────


def test_hash_comment_inside_code_fence_is_not_a_heading():
    md = "# 標題\n\n```powershell\n# 1. 建立資料夾\nmkdir x\n# 2. 下載\n```\n\n結尾文字。\n"
    r = chunk_markdown(md)
    assert [c.heading_path for c in r.chunks] == [("標題",)]
    assert "# 1. 建立資料夾" in r.chunks[0].text and r.chunks[0].has_code


def test_tilde_fence_and_longer_outer_fence_are_handled():
    md = "# T\n\n~~~\n# 不是標題\n~~~\n\n````markdown\n```python\n# 也不是標題\n```\n````\n"
    r = chunk_markdown(md)
    assert len(r.chunks) == 1 and r.chunks[0].heading_path == ("T",)
    assert "# 不是標題" in r.chunks[0].text and "# 也不是標題" in r.chunks[0].text


def test_inline_triple_backticks_do_not_open_a_code_block():
    r = chunk_markdown("# T\n\n```行內``` 程式碼\n\n## 後面仍是標題\n\n文字。\n")
    assert not r.chunks[0].has_code
    assert "## 後面仍是標題" in r.chunks[0].text


def test_unclosed_fence_gives_warning_and_keeps_content():
    r = chunk_markdown("# T\n\n```python\nprint(1)\n")
    assert r.warnings and "沒有結尾" in r.warnings[0]
    assert "print(1)" in r.chunks[0].text


def test_oversize_code_block_is_split_into_valid_fenced_blocks_without_losing_lines():
    code = [f"line_{i:03d} = {i}" for i in range(120)]
    r = chunk_markdown("# T\n\n```python\n" + "\n".join(code) + "\n```\n", min_chars=0)
    assert len(r.chunks) >= 2
    for c in r.chunks:
        lines = c.text.split("\n")
        assert c.char_count <= 800
        assert lines[0] == "```python" and lines[-1] == "```"  # 每一段都是完整的程式碼區塊
    got = [ln for c in r.chunks for ln in c.text.split("\n") if ln.startswith("line_")]
    assert got == code  # 順序不變、沒有遺漏、沒有重複（程式碼不做 overlap）


# ───────────────────────── 表格、段落、分隔線 ─────────────────────────


def test_oversize_table_is_split_and_each_part_keeps_the_header():
    rows = [f"| r{i:03d} | {'x' * 30} |" for i in range(40)]
    md = "# T\n\n| 欄A | 欄B |\n| --- | --- |\n" + "\n".join(rows) + "\n"
    r = chunk_markdown(md, min_chars=0)
    assert len(r.chunks) >= 2
    for c in r.chunks:
        lines = c.text.split("\n")
        assert c.char_count <= 800
        assert lines[0] == "| 欄A | 欄B |" and lines[1] == "| --- | --- |"
    got = [ln for c in r.chunks for ln in c.text.split("\n") if ln.startswith("| r")]
    assert got == rows


def test_thematic_break_is_removed_but_table_separator_is_kept():
    r = chunk_markdown("# T\n\n甲。\n\n---\n\n乙。\n\n| a | b |\n| --- | --- |\n| 1 | 2 |\n")
    text = r.chunks[0].text
    assert "\n---\n" not in text and "| --- | --- |" in text
    assert "甲。" in text and "乙。" in text


def test_overlap_repeats_last_lines_between_pieces_of_a_long_section_only():
    bullets = [f"- 第{i:02d}點：{'說明文字' * 12}" for i in range(30)]  # 一行約 55 字
    other = [f"- 另一節{i:02d}：{'補充文字' * 12}" for i in range(20)]
    md = "# T\n\n" + "\n".join(bullets) + "\n\n# U\n\n" + "\n".join(other) + "\n"
    r = chunk_markdown(md, max_chars=400, overlap_chars=100, min_chars=0)
    t_chunks = [c for c in r.chunks if c.heading_path == ("T",)]
    assert len(t_chunks) >= 3
    for a, b in zip(t_chunks, t_chunks[1:]):
        assert a.text.split("\n")[-1] == b.text.split("\n")[0]  # 上一段最後一行 = 下一段第一行
    assert all("另一節" not in c.text for c in t_chunks)  # 不同章節之間不重疊
    u_first = next(c for c in r.chunks if c.heading_path == ("U",))
    assert u_first.text.startswith("- 另一節00")
    got = {ln for c in t_chunks for ln in c.text.split("\n")}
    assert set(bullets) <= got


def test_overlap_is_not_carried_for_tiny_leftovers():
    # 上一段結尾只剩一行引用符號 ">"，不該被當成重疊帶到下一段
    md = "# T\n\n> " + txt("引", 100) + "\n>\n\n" + "\n".join(f"| a{i} | {'x' * 30} |" for i in range(30)) + "\n"
    md = md.replace("| a0 |", "| 欄 | 欄 |\n| --- | --- |\n| a0 |", 1)
    for c in chunk_markdown(md, min_chars=0).chunks:
        assert not c.text.startswith(">\n")


# ───────────────────────── 合併太短的章節、空章節 ─────────────────────────


def test_small_sections_merge_with_siblings_and_path_becomes_common_parent():
    md = (
        f"# W\n\n{txt('導言')}\n\n"
        "## 甲節\n\n短甲。\n\n"
        "## 乙節\n\n短乙。\n\n"
        f"## 丙節\n\n{txt('丙')}\n"
    )
    r = chunk_markdown(md, min_chars=200)
    assert len(r.chunks) == 2
    merged = r.chunks[1]
    assert merged.heading_path == ("W",)  # 兩個不同小節合在一起，路徑退回共同的上一層
    assert all(h in merged.text for h in ("## 甲節", "## 乙節", "## 丙節"))  # 但小標題仍留在內容裡
    assert merged.char_count <= 800


def test_small_section_never_merges_across_top_level_headings():
    md = f"# W01\n\n{txt('甲', 300)}\n\n# W02\n\n短。\n"
    r = chunk_markdown(md, min_chars=200)
    assert [c.heading_path for c in r.chunks] == [("W01",), ("W02",)]
    assert r.chunks[1].char_count < 200  # 太短但不併入別週


def test_empty_sections_are_reported_and_produce_no_chunk():
    md = (
        f"# A\n\n{txt('甲', 100)}\n\n"
        "## 空的\n\n"
        f"## 有內容\n\n{txt('乙', 100)}\n\n"
        "## 只有符號\n\n- \n- \n"
    )
    r = chunk_markdown(md)
    assert ("A", "空的") in r.empty_sections and ("A", "只有符號") in r.empty_sections
    assert ("A", "有內容") not in r.empty_sections
    assert all("## 空的" not in c.text and "## 只有符號" not in c.text for c in r.chunks)


def test_document_with_only_headings_gives_no_chunks_and_a_warning():
    r = chunk_markdown("# 只有標題\n\n## 還是只有標題\n")
    assert r.chunks == [] and r.warnings
    assert r.empty_sections == [("只有標題",)]  # 整棵子樹都沒內容，只報最上面那個


# ───────────────────────── 行號、文字格式、雜項 ─────────────────────────


def test_line_numbers_point_back_to_the_source():
    md = "# 標題\n\n第一段。\n\n```\ncode\n```\n"
    c = chunk_markdown(md).chunks[0]
    assert (c.start_line, c.end_line) == (1, 7)


def test_crlf_and_bom_give_the_same_result_and_hash():
    lf = "# T\n\n內容。\n\n## S\n\n更多。\n"
    crlf = "﻿" + lf.replace("\n", "\r\n")
    a, b = chunk_markdown(lf), chunk_markdown(crlf)
    assert [(c.heading_path, c.text) for c in a.chunks] == [(c.heading_path, c.text) for c in b.chunks]
    assert content_hash(lf) == content_hash(crlf)


def test_content_hash_changes_with_content():
    assert content_hash("a") != content_hash("b")
    assert len(content_hash("a")) == 64


def test_embedding_text_starts_with_heading_path():
    c = chunk_markdown(f"# W01\n\n{txt('甲')}\n\n## 1.1 安裝\n\n{txt('乙')}\n", min_chars=0).chunks[1]
    assert c.embedding_text().startswith("W01 › 1.1 安裝\n")
    assert c.embedding_text().endswith(c.text)


def test_result_is_deterministic():
    md = f"# A\n\n{txt('甲', 900)}\n\n## B\n\n{txt('乙', 900)}\n"
    assert chunk_markdown(md).chunks == chunk_markdown(md).chunks


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_chars": 50},
        {"overlap_chars": -1},
        {"max_chars": 800, "overlap_chars": 400},
        {"min_chars": 800},
    ],
)
def test_invalid_settings_raise(kwargs):
    with pytest.raises(ValueError):
        chunk_markdown("# T\n\n內容。\n", **kwargs)


# ───────────────────────── 整體性質：用一份合成教材檢查 ─────────────────────────


def synthetic_doc() -> str:
    parts = ["# 手冊 {#Top}", "", txt("簡介", 120), ""]
    for w in range(1, 4):
        parts += [f"# W0{w} — 第{w}週 {{#W{w}}}", "", txt(f"導言{w}", 260), ""]
        for s in range(1, 4):
            parts += [f"## {w}.{s} 小節", "", txt(f"文{w}{s}", 150 + 120 * s), ""]
            parts += ["```powershell", "# 註解一", f"echo {w}{s}", "# 註解二", "```", ""]
            if s == 2:
                parts += ["| 欄一 | 欄二 |", "| --- | --- |"]
                parts += [f"| r{i} | {'x' * 25} |" for i in range(15)] + [""]
            if s == 3:
                parts += [f"- 重點{i}：{'說明' * 20}" for i in range(12)] + [""]
    return "\n".join(parts)


@pytest.mark.parametrize("max_chars,overlap,min_chars", [(800, 200, 200), (400, 100, 100), (300, 50, 0), (1200, 300, 400)])
def test_no_chunk_exceeds_max_chars_and_fences_stay_balanced(max_chars, overlap, min_chars):
    r = chunk_markdown(synthetic_doc(), max_chars=max_chars, overlap_chars=overlap, min_chars=min_chars)
    assert r.chunks
    for c in r.chunks:
        assert c.char_count <= max_chars, (c.index, c.char_count)
        fences = [ln for ln in c.text.split("\n") if re.match(r"^\s*```", ln)]
        assert len(fences) % 2 == 0, c.index  # 沒有任何一段把程式碼區塊切成一半
        assert c.text.strip()
    assert [c.index for c in r.chunks] == list(range(len(r.chunks)))


def test_no_content_line_is_lost():
    md = synthetic_doc()
    r = chunk_markdown(md)  # 預設 800：合成教材的每一行都不超過 800 字，所以每一行都該原樣出現
    have = {ln for c in r.chunks for ln in c.text.split("\n")}
    in_fence = False
    for ln in md.split("\n"):
        if ln.startswith("```"):
            in_fence = not in_fence
        elif not ln.strip() or (not in_fence and ln.startswith("#")):
            continue  # 空行；標題在 heading_path（或合併時留在內容裡）
        assert ln in have, ln
    assert all("註解" not in t for c in r.chunks for t in c.heading_path)  # 程式碼註解沒有變成標題
