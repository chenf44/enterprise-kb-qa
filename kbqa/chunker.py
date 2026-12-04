"""按文档结构切分：一个小节（标题下的正文）尽量作为一个片段，并记录它的标题路径。

为什么不按固定字数切：固定字数会把一条规则从中间切断，检索到半句话，大模型就容易答错。
按标题切能保证片段语义完整，标题路径还能帮检索判断“这段话在讲什么”。
"""
from __future__ import annotations

import re
from dataclasses import dataclass

_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_FENCE = re.compile(r"^\s*(```|~~~)")


@dataclass
class Chunk:
    heading: str   # 例如 "常见问题 > 报错 691"
    text: str


def _split_long(text: str, max_chars: int, overlap: int) -> list[str]:
    """超长小节：先按段落拼装，单个段落仍超长时再带重叠地硬切。"""
    pieces: list[str] = []
    current = ""
    for para in re.split(r"\n\s*\n", text):
        para = para.strip()
        if not para:
            continue
        if len(para) > max_chars:
            if current:
                pieces.append(current)
                current = ""
            step = max(1, max_chars - overlap)
            for start in range(0, len(para), step):
                pieces.append(para[start:start + max_chars])
                if start + max_chars >= len(para):
                    break
            continue
        if current and len(current) + len(para) + 2 > max_chars:
            pieces.append(current)
            current = para
        else:
            current = f"{current}\n\n{para}" if current else para
    if current:
        pieces.append(current)
    return pieces


def split_markdown(text: str, max_chars: int = 800, overlap: int = 100, doc_title: str = "") -> list[Chunk]:
    chunks: list[Chunk] = []
    stack: list[tuple[int, str]] = []   # (级别, 标题)
    buf: list[str] = []
    in_fence = False

    def flush() -> None:
        body = "\n".join(buf).strip()
        buf.clear()
        if not body:
            return
        # 与文档标题重复的一级标题不放进路径，避免 “VPN 接入指南 > VPN 接入指南”
        names = [name for _, name in stack if name != doc_title]
        heading = " > ".join(names)
        parts = [body] if len(body) <= max_chars else _split_long(body, max_chars, overlap)
        chunks.extend(Chunk(heading=heading, text=p) for p in parts)

    for line in text.splitlines():
        if _FENCE.match(line):
            in_fence = not in_fence
            buf.append(line)
            continue
        m = None if in_fence else _HEADING.match(line)
        if m:
            flush()
            level = len(m.group(1))
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, m.group(2).strip()))
        else:
            buf.append(line)
    flush()
    return chunks
