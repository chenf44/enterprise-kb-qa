"""把文件读成统一的 Document：正文统一转成带标题层级的 Markdown 文本，外加元数据。

元数据来源：
- .md / .txt：文件开头的 YAML front matter（--- 包起来的那段）
- .pdf / .docx：同目录下的 <文件名>.meta.yaml（可选）
字段：title 标题、owner 负责人、updated 更新日期、access 可见的用户组列表（all 表示所有人）
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

SUPPORTED = {".md", ".markdown", ".txt", ".pdf", ".docx"}
_FRONT_MATTER = re.compile(r"\A---\s*\n(.*?)\n---\s*\n?", re.S)


@dataclass
class Document:
    doc_id: str            # 相对文档目录的路径，作为唯一标识
    title: str
    text: str
    owner: str = ""
    updated: str = ""
    access: list[str] = field(default_factory=list)
    hash: str = ""


def list_files(docs_dir: str | Path) -> list[Path]:
    root = Path(docs_dir)
    return sorted(
        p for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in SUPPORTED and not p.name.startswith((".", "~$"))
    )


def _read_text(path: Path) -> str:
    raw = path.read_bytes()
    for enc in ("utf-8-sig", "gb18030"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def _read_docx(path: Path) -> str:
    try:
        import docx  # python-docx
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("读取 .docx 需要先安装：pip install python-docx") from exc
    lines = []
    for para in docx.Document(str(path)).paragraphs:
        text = para.text.strip()
        if not text:
            continue
        style = (para.style.name or "") if para.style is not None else ""
        m = re.match(r"(?:Heading|标题)\s*(\d)", style)
        if m:
            lines.append("#" * int(m.group(1)) + " " + text)
        elif style.lower() == "title":
            lines.append("# " + text)
        else:
            lines.append(text)
    return "\n\n".join(lines)


def _read_pdf(path: Path) -> str:
    try:
        from pypdf import PdfReader
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("读取 .pdf 需要先安装：pip install pypdf") from exc
    parts = []
    for i, page in enumerate(PdfReader(str(path)).pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            # 每页作为一个小节，这样引用时能指到页码
            parts.append(f"## 第 {i} 页\n\n{text}")
    return "\n\n".join(parts)


def _as_list(value) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [v.strip() for v in value.split(",") if v.strip()]
    return [str(v).strip() for v in value if str(v).strip()]


def load_document(path: Path, docs_dir: str | Path, default_access: list[str]) -> Document:
    root = Path(docs_dir)
    suffix = path.suffix.lower()
    meta: dict = {}
    hasher = hashlib.sha256(path.read_bytes())

    if suffix in {".md", ".markdown", ".txt"}:
        text = _read_text(path)
        m = _FRONT_MATTER.match(text)
        if m:
            try:
                meta = yaml.safe_load(m.group(1)) or {}
            except yaml.YAMLError:
                meta = {}
            if isinstance(meta, dict):
                text = text[m.end():]
            else:
                meta = {}
    elif suffix == ".docx":
        text = _read_docx(path)
    elif suffix == ".pdf":
        text = _read_pdf(path)
    else:  # pragma: no cover
        raise ValueError(f"不支持的文件类型：{path}")

    sidecar = path.with_name(path.name + ".meta.yaml")
    if sidecar.exists():
        hasher.update(sidecar.read_bytes())
        extra = yaml.safe_load(sidecar.read_text(encoding="utf-8")) or {}
        if isinstance(extra, dict):
            meta = {**meta, **extra}

    title = str(meta.get("title") or "").strip()
    if not title:
        m = re.search(r"^#\s+(.+)$", text, re.M)
        title = m.group(1).strip() if m else path.stem

    access = _as_list(meta.get("access")) if "access" in meta else list(default_access)
    # 默认权限变化也要触发重新入库
    hasher.update(("|".join(access)).encode("utf-8"))

    return Document(
        doc_id=path.relative_to(root).as_posix(),
        title=title,
        text=text.strip(),
        owner=str(meta.get("owner") or ""),
        updated=str(meta.get("updated") or ""),
        access=access,
        hash=hasher.hexdigest(),
    )
