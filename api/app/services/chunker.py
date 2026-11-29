"""把 Markdown 教材切成一小段一小段（chunk），之後每一段拿去算向量。

做法（Demo 被問到可以直接講）：
  1. 依標題（# ~ ######）把文件分成「章節」，每一段都記得自己的標題路徑，例如
     「W03 › Part 1 › 1.3 環境安裝」，之後回答時可以當出處
  2. 程式碼區塊（```）裡的 # 是註解、不是標題；程式碼區塊與表格盡量不被切成兩半
  3. 整個章節放得下（<= max_chars）就整個當一段；放不下才往下一層標題切，
     還是太長就依段落、行切，相鄰兩段保留一點重疊（overlap），避免答案剛好被切在邊界
  4. 太短的章節（< min_chars）和相鄰章節合併，避免一段只有一兩句話；
     但不會跨過最上層標題（例如不同週）合併
  5. 只有標題、沒有內容的章節不產生 chunk，只在結果的 empty_sections 裡回報

這個檔案不碰資料庫、不呼叫 AI，方便單獨測試。
"""
import hashlib
import itertools
import re
from dataclasses import dataclass, field, replace

DEFAULT_MAX_CHARS = 800
DEFAULT_OVERLAP_CHARS = 200
DEFAULT_MIN_CHARS = 200

# 程式碼區塊的圍欄：``` 或 ~~~（前面允許縮排，因為清單裡的程式碼常常有縮排）
_FENCE = re.compile(r"^\s*(`{3,}|~{3,})(.*)$")
# 標題：1~6 個 #，後面要有空白（所以 #hashtag 不算標題）
_HEADING = re.compile(r"^ {0,3}(#{1,6})[ \t]+(.*?)[ \t]*$")
_CLOSING_HASHES = re.compile(r"[ \t]+#+$")
# 標題後面的 {#anchor}，教材拿來做頁內連結
_ANCHOR = re.compile(r"\s*\{#([^{}\s]+)\}\s*$")
# 分隔線 --- *** ___
_RULE = re.compile(r"^ {0,3}([-*_])(?:[ \t]*\1){2,}[ \t]*$")
# 表格的第二行：| --- | :---: |
_TABLE_SEP = re.compile(r"^\s*\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)*\|?\s*$")
# 只有清單符號、沒有文字的段落（教材裡留白的 "- "）
_EMPTY_PARA = re.compile(r"[\s\-*+>]*")
_EMPTY_CHARS = re.compile(r"[\s\-*+>|#`~]")
_MIN_OVERLAP_TEXT = 20  # 重疊的內容至少要有這麼多「真正的字」才值得帶
_ZERO_WIDTH = {ord(c): None for c in "​‌‍⁠﻿"}
_SENTENCE_END = re.compile(r"(?<=[。！？!?；;])")


@dataclass(frozen=True)
class Chunk:
    """切好的一段。"""

    index: int  # 在整份文件裡的順序，從 0 開始
    heading_path: tuple[str, ...]  # 標題路徑（已去掉 {#anchor}），空的代表第一個標題之前的內容
    anchor: str | None  # 路徑上最近一個 {#anchor}，例如 "PublicURL"
    text: str  # 內容（不含 heading_path 本身那幾行標題）
    start_line: int  # 在原文的起始行（從 1 算起）
    end_line: int
    has_code: bool  # 裡面有沒有程式碼區塊

    @property
    def title(self) -> str:
        return self.heading_path[-1] if self.heading_path else ""

    @property
    def char_count(self) -> int:
        return len(self.text)

    def embedding_text(self) -> str:
        """拿去算向量的文字：標題路徑 + 內容。標題也是意思的一部分，一起算比較準。"""
        head = " › ".join(self.heading_path)
        return f"{head}\n{self.text}" if head else self.text


@dataclass
class ChunkingResult:
    chunks: list[Chunk]
    empty_sections: list[tuple[str, ...]] = field(default_factory=list)  # 只有標題、沒有內容的章節
    warnings: list[str] = field(default_factory=list)


# ───────────────────────── 內部資料結構 ─────────────────────────


@dataclass
class _Block:
    """Markdown 的一個「區塊」：標題、段落、表格、程式碼區塊。"""

    kind: str  # heading | para | table | code
    lines: list[str]
    start: int  # 在原文的行號（從 1 算起）
    end: int
    level: int = 0  # 只有標題用
    title: str = ""
    anchor: str | None = None
    cont: bool = False  # True＝接在前一個區塊後面、中間只換行（同一個段落被切開時用）

    @property
    def text(self) -> str:
        return "\n".join(self.lines)


@dataclass
class _Node:
    """標題樹的一個節點：一個標題 + 它底下的內容與子標題。"""

    uid: int
    level: int
    title: str
    anchor: str | None
    heading: _Block | None
    own: list[_Block] = field(default_factory=list)  # 標題後面、第一個子標題之前的內容
    children: list["_Node"] = field(default_factory=list)


# (節點編號, 標題層級, 標題文字, anchor)
_PathItem = tuple[int, int, str, str | None]


@dataclass
class _Unit:
    """還沒變成 Chunk 的一段（合併前）。"""

    path: tuple[_PathItem, ...]
    blocks: list[_Block]
    root: int  # 屬於哪個最上層章節；不同 root 不會互相合併
    start: int
    end: int
    group: int | None = None  # 同一個太長章節切出來的幾段，彼此不再合併（避免 overlap 重複）


# ───────────────────────── 解析 ─────────────────────────


def _normalize(text: str) -> list[str]:
    text = text.translate(_ZERO_WIDTH).replace("\r\n", "\n").replace("\r", "\n")
    return [line.rstrip() for line in text.split("\n")]


def _split_anchor(title: str) -> tuple[str, str | None]:
    m = _ANCHOR.search(title)
    if not m:
        return title.strip(), None
    return title[: m.start()].strip(), m.group(1)


def _is_table(lines: list[str]) -> bool:
    return len(lines) >= 2 and "|" in lines[0] and bool(_TABLE_SEP.match(lines[1]))


def _heading_line(level: int, title: str) -> str:
    return f"{'#' * level} {title}"


def _parse_blocks(lines: list[str], warnings: list[str]) -> list[_Block]:
    blocks: list[_Block] = []
    para: list[str] = []
    para_start = 0
    fence: tuple[str, int] | None = None  # (圍欄字元, 長度)
    code: list[str] = []
    code_start = 0

    def flush_para() -> None:
        nonlocal para
        if para and not _EMPTY_PARA.fullmatch("\n".join(para)):
            kind = "table" if _is_table(para) else "para"
            blocks.append(_Block(kind, para, para_start, para_start + len(para) - 1))
        para = []

    for no, line in enumerate(lines, start=1):
        if fence:  # 在程式碼區塊裡：一律當程式碼，直到遇到同種、不短於開頭的圍欄
            code.append(line)
            m = _FENCE.match(line)
            if m and m.group(1)[0] == fence[0] and len(m.group(1)) >= fence[1] and not m.group(2).strip():
                blocks.append(_Block("code", code, code_start, no))
                fence, code = None, []
            continue
        m = _FENCE.match(line)
        # ```foo``` 這種寫在同一行的是行內程式碼，不是圍欄
        if m and not (m.group(1)[0] == "`" and "`" in m.group(2)):
            flush_para()
            fence = (m.group(1)[0], len(m.group(1)))
            code, code_start = [line], no
            continue
        h = _HEADING.match(line)
        if h:
            flush_para()
            level = len(h.group(1))
            title, anchor = _split_anchor(_CLOSING_HASHES.sub("", h.group(2)))
            blocks.append(_Block("heading", [_heading_line(level, title)], no, no, level, title, anchor))
            continue
        if not line.strip() or _RULE.match(line):
            flush_para()
            continue
        if not para:
            para_start = no
        para.append(line)
    flush_para()
    if fence:
        warnings.append(f"第 {code_start} 行開始的程式碼區塊沒有結尾，已當成程式碼處理到檔案結束")
        blocks.append(_Block("code", code, code_start, len(lines)))
    return blocks


def _build_tree(blocks: list[_Block]) -> _Node:
    uid = itertools.count(1)
    root = _Node(0, 0, "", None, None)
    stack = [root]
    for b in blocks:
        if b.kind == "heading":
            while stack[-1].level >= b.level:
                stack.pop()
            node = _Node(next(uid), b.level, b.title, b.anchor, b)
            stack[-1].children.append(node)
            stack.append(node)
        else:
            stack[-1].own.append(b)
    return root


def _has_content(node: _Node) -> bool:
    return bool(node.own) or any(_has_content(c) for c in node.children)


def _collect_empty(node: _Node, path: tuple[str, ...], out: list[tuple[str, ...]]) -> None:
    for child in node.children:
        cpath = path + (child.title,)
        if _has_content(child):
            _collect_empty(child, cpath, out)
        else:
            out.append(cpath)  # 整個子樹都沒內容：只報最上面那一個


def _flatten(node: _Node) -> list[_Block]:
    """節點底下所有內容，子標題也留成一行（這樣合併後還看得出哪段屬於哪個小標題）。"""
    out = list(node.own)
    for child in node.children:
        if _has_content(child):
            out.append(child.heading)
            out.extend(_flatten(child))
    return out


def _size(blocks: list[_Block]) -> int:
    """區塊接起來後的字元數（區塊之間空一行；同一個段落切開的則只換行）。"""
    return sum(len(b.text) for b in blocks) + sum(1 if b.cont else 2 for b in blocks[1:])


def _join(blocks: list[_Block]) -> str:
    out: list[str] = []
    for i, b in enumerate(blocks):
        if i:
            out.append("\n" if b.cont else "\n\n")
        out.append(b.text)
    return "".join(out)


# ───────────────────────── 切太長的區塊 ─────────────────────────


def _hard_split(text: str, max_chars: int) -> list[str]:
    """一行太長：先依句號切，還是太長才硬切。"""
    out: list[str] = []
    cur = ""
    for piece in (p for p in _SENTENCE_END.split(text) if p):
        while len(piece) > max_chars:
            if cur:
                out.append(cur)
                cur = ""
            out.append(piece[:max_chars])
            piece = piece[max_chars:]
        if len(cur) + len(piece) > max_chars:
            out.append(cur)
            cur = piece
        else:
            cur += piece
    if cur:
        out.append(cur)
    return out


def _lines_with_numbers(b: _Block, first_index: int = 0) -> list[tuple[int, str]]:
    return [(b.start + first_index + i, ln) for i, ln in enumerate(b.lines[first_index:])]


def _pack_lines(numbered: list[tuple[int, str]], budget: int) -> list[list[tuple[int, str]]]:
    """把「(行號, 文字)」依序裝進多個盒子，每個盒子（用換行連起來）不超過 budget 字。"""
    boxes: list[list[tuple[int, str]]] = []
    cur: list[tuple[int, str]] = []
    cur_len = 0
    for no, ln in numbered:
        pieces = _hard_split(ln, budget) if len(ln) > budget else [ln]
        for piece in pieces:
            add = len(piece) + (1 if cur else 0)
            if cur and cur_len + add > budget:
                boxes.append(cur)
                cur, cur_len, add = [], 0, len(piece)
            cur.append((no, piece))
            cur_len += add
    if cur:
        boxes.append(cur)
    return boxes


def _split_block(b: _Block, max_chars: int) -> list[_Block]:
    if len(b.text) <= max_chars:
        return [b]
    if b.kind == "code":
        return _split_code(b, max_chars)
    if b.kind == "table" and len(b.lines) > 2:
        parts = _split_table(b, max_chars)
        if parts:
            return parts
    # 一般段落：拆成「一行一個小區塊」，之後裝盒子時才能精準地重疊到行
    out: list[_Block] = []
    for no, ln in _lines_with_numbers(b):
        pieces = _hard_split(ln, max_chars) if len(ln) > max_chars else [ln]
        for piece in pieces:
            out.append(_Block(b.kind, [piece], no, no, cont=bool(out)))
    return out


def _split_code(b: _Block, max_chars: int) -> list[_Block]:
    """太長的程式碼區塊：每一段都補上開頭與結尾圍欄，保持是完整的程式碼區塊。"""
    opening = b.lines[0]
    closed = len(b.lines) > 1 and bool(_FENCE.match(b.lines[-1])) and not _FENCE.match(b.lines[-1]).group(2).strip()
    marker = _FENCE.match(opening).group(1)
    closing = b.lines[-1] if closed else marker
    inner_end = len(b.lines) - 1 if closed else len(b.lines)
    inner = [(b.start + i, b.lines[i]) for i in range(1, inner_end)]
    budget = max_chars - len(opening) - len(closing) - 2
    if budget < 50:
        budget = max_chars // 2
    parts = [
        _Block("code", [opening] + [ln for _, ln in box] + [closing], box[0][0], box[-1][0])
        for box in _pack_lines(inner, budget)
    ]
    return parts or [b]


def _split_table(b: _Block, max_chars: int) -> list[_Block]:
    """太長的表格：每一段都帶著表頭（前兩行），所以單獨看也知道每欄是什麼。"""
    header = b.lines[:2]
    head_len = sum(len(x) for x in header) + 2
    if head_len >= max_chars // 2:
        return []
    rows = [(b.start + i, b.lines[i]) for i in range(2, len(b.lines))]
    return [
        _Block("table", header + [ln for _, ln in box], box[0][0], box[-1][0])
        for box in _pack_lines(rows, max_chars - head_len)
    ]


def _overlap_tail(blocks: list[_Block], overlap_chars: int, room: int) -> list[_Block]:
    """取出上一段結尾的幾行（只取一般文字，不重複帶程式碼、表格），當作下一段的開頭。"""
    limit = min(overlap_chars, room)
    tail: list[tuple[int, str]] = []
    total = 0
    for b in reversed(blocks):
        if b.kind != "para":
            break
        done = False
        for no, ln in reversed(_lines_with_numbers(b)):
            add = len(ln) + (1 if tail else 0)
            if total + add > limit:
                done = True
                break
            tail.insert(0, (no, ln))
            total += add
        if done:
            break
    # 重疊內容太少（例如只剩一行引用符號 >）沒有幫助，只會變成雜訊，就不帶了
    if len(_EMPTY_CHARS.sub("", "".join(ln for _, ln in tail))) < _MIN_OVERLAP_TEXT:
        return []
    return [_Block("para", [ln for _, ln in tail], tail[0][0], tail[-1][0])]


def _pack(blocks: list[_Block], max_chars: int, overlap_chars: int) -> list[list[_Block]]:
    """把一串區塊裝進多個不超過 max_chars 的盒子，盒子之間保留一點重疊。"""
    pieces: list[_Block] = []
    for b in blocks:
        pieces.extend(_split_block(b, max_chars))
    boxes: list[list[_Block]] = []
    cur: list[_Block] = []
    for b in pieces:
        if cur and _size(cur + [b]) > max_chars:
            boxes.append(cur)
            cur = _overlap_tail(cur, overlap_chars, max_chars - len(b.text) - 2)
        cur.append(b)
    if cur:
        boxes.append(cur)
    for box in boxes:  # 每個盒子的第一個區塊前面沒有東西，不能是「接續」
        if box[0].cont:
            box[0] = replace(box[0], cont=False)
    return boxes


# ───────────────────────── 產生每一段、合併太短的 ─────────────────────────


@dataclass
class _Ctx:
    max_chars: int
    overlap_chars: int
    units: list[_Unit] = field(default_factory=list)
    groups: "itertools.count[int]" = field(default_factory=lambda: itertools.count(1))


def _emit(node: _Node, path: tuple[_PathItem, ...], root_id: int, ctx: _Ctx) -> None:
    here = path + ((node.uid, node.level, node.title, node.anchor),) if node.level else path
    if not _has_content(node):
        return
    flat = _flatten(node)
    # 整個章節放得下 → 一整段。（整份文件那個「虛擬的最上層」例外：它不是真的章節，
    # 有標題就一定要依標題切，不然整份短文件會變成一段、而且沒有標題路徑）
    if _size(flat) <= ctx.max_chars and (node.level > 0 or not node.children):
        start = node.heading.start if node.heading else flat[0].start
        ctx.units.append(_Unit(here, flat, root_id, start, max(b.end for b in flat)))
        return
    if node.own:  # 放不下：先切自己的內容，再處理子章節
        gid = next(ctx.groups)
        for box in _pack(node.own, ctx.max_chars, ctx.overlap_chars):
            ctx.units.append(
                _Unit(here, box, root_id, min(b.start for b in box), max(b.end for b in box), gid)
            )
    for i, child in enumerate(node.children):
        _emit(child, here, i if node.level == 0 else root_id, ctx)


def _merged(a: _Unit, b: _Unit) -> _Unit:
    common = 0
    while common < min(len(a.path), len(b.path)) and a.path[common] == b.path[common]:
        common += 1

    def heads(path: tuple[_PathItem, ...]) -> list[_Block]:
        return [_Block("heading", [_heading_line(p[1], p[2])], 0, 0) for p in path[common:]]

    blocks = heads(a.path) + a.blocks + heads(b.path) + b.blocks
    return _Unit(a.path[:common], blocks, a.root, min(a.start, b.start), max(a.end, b.end))


def _can_merge(a: _Unit, b: _Unit, max_chars: int) -> bool:
    if a.root != b.root or (a.group is not None and a.group == b.group):
        return False
    return _size(_merged(a, b).blocks) <= max_chars


def _merge_small(units: list[_Unit], min_chars: int, max_chars: int) -> list[_Unit]:
    out: list[_Unit] = []
    i = 0
    while i < len(units):
        u = units[i]
        i += 1
        while _size(u.blocks) < min_chars and i < len(units) and _can_merge(u, units[i], max_chars):
            u = _merged(u, units[i])
            i += 1
        out.append(u)
    final: list[_Unit] = []  # 還是太短、沒辦法往後合併的，試著併入前一段
    for u in out:
        if final and _size(u.blocks) < min_chars and _can_merge(final[-1], u, max_chars):
            final[-1] = _merged(final[-1], u)
        else:
            final.append(u)
    return final


# ───────────────────────── 對外的函式 ─────────────────────────


def chunk_markdown(
    text: str,
    *,
    max_chars: int = DEFAULT_MAX_CHARS,
    overlap_chars: int = DEFAULT_OVERLAP_CHARS,
    min_chars: int = DEFAULT_MIN_CHARS,
) -> ChunkingResult:
    """把 Markdown 文字切成 Chunk。

    max_chars     一段最多幾個字元（預設 800）
    overlap_chars 一個太長的章節被切開時，相鄰兩段重疊幾個字元（預設 200）
    min_chars     少於這麼多字元的段落會嘗試和相鄰段落合併（預設 200）
    """
    if max_chars < 100:
        raise ValueError("max_chars 太小（至少 100）")
    if not 0 <= overlap_chars < max_chars // 2:
        raise ValueError("overlap_chars 必須 >= 0 且小於 max_chars 的一半")
    if not 0 <= min_chars < max_chars:
        raise ValueError("min_chars 必須 >= 0 且小於 max_chars")

    warnings: list[str] = []
    blocks = _parse_blocks(_normalize(text), warnings)
    tree = _build_tree(blocks)

    empty: list[tuple[str, ...]] = []
    _collect_empty(tree, (), empty)

    ctx = _Ctx(max_chars, overlap_chars)
    _emit(tree, (), -1, ctx)
    units = _merge_small(ctx.units, min_chars, max_chars)

    chunks = [
        Chunk(
            index=i,
            heading_path=tuple(p[2] for p in u.path),
            anchor=next((p[3] for p in reversed(u.path) if p[3]), None),
            text=_join(u.blocks),
            start_line=u.start,
            end_line=u.end,
            has_code=any(b.kind == "code" for b in u.blocks),
        )
        for i, u in enumerate(units)
    ]
    if not chunks:
        warnings.append("沒有切出任何內容（檔案是空的，或只有標題）")
    return ChunkingResult(chunks, empty, warnings)


def content_hash(text: str) -> str:
    """整份文件內容的指紋（sha256）。之後判斷「同一份文件是不是重複上傳」用。"""
    return hashlib.sha256("\n".join(_normalize(text)).encode("utf-8")).hexdigest()
