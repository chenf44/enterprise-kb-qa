"""入库脚本：扫描文档目录，只处理新增和改动过的文件，删除已经不存在的文件。

用法：
    python -m kbqa.ingest              增量入库
    python -m kbqa.ingest --rebuild    清空后全部重建（更换向量模型后必须这样做）
    python -m kbqa.ingest --no-embed   只建关键词索引，不调用向量模型（没装模型时先看效果）
"""
from __future__ import annotations

import argparse
import sys

from .chunker import split_markdown
from .config import load_config
from .llm import ModelError, OpenAICompatClient
from .loader import list_files, load_document
from .store import Store
from .text import tokenize


def run(cfg: dict, rebuild: bool = False, embed: bool = True, verbose: bool = True) -> dict:
    def say(msg: str) -> None:
        if verbose:
            print(msg, flush=True)

    store = Store(cfg["paths"]["db"])
    ec = cfg["embedding"]
    embedder = OpenAICompatClient(ec["base_url"], ec["api_key"], ec["model"], ec.get("timeout", 180))

    # 向量模型变了，旧向量就不能再用，必须全部重建
    if embed:
        old_model = store.get_meta("embedding_model")
        if old_model and old_model != ec["model"] and not rebuild:
            say(f"向量模型由 {old_model} 变为 {ec['model']}，自动全部重建。")
            rebuild = True
    if rebuild:
        store.clear_index()

    files = list_files(cfg["paths"]["docs"])
    if not files:
        say(f"文档目录里没有可处理的文件：{cfg['paths']['docs']}")

    known = store.doc_hashes()
    missing_vec = store.docs_missing_embeddings() if embed else set()
    summary = {"added": 0, "updated": 0, "unchanged": 0, "removed": 0, "failed": 0, "chunks": 0}
    seen: set[str] = set()

    for path in files:
        try:
            doc = load_document(path, cfg["paths"]["docs"], cfg.get("default_access", ["all"]))
        except Exception as exc:  # 单个文件坏了不影响其他文件
            summary["failed"] += 1
            say(f"  [失败] {path.name}：{exc}")
            continue
        seen.add(doc.doc_id)

        if known.get(doc.doc_id) == doc.hash and doc.doc_id not in missing_vec:
            summary["unchanged"] += 1
            continue

        pieces = split_markdown(doc.text, cfg["chunking"]["max_chars"],
                                cfg["chunking"]["overlap"], doc_title=doc.title)
        if not pieces:
            summary["failed"] += 1
            say(f"  [跳过] {doc.doc_id}：没有提取到正文（扫描版 PDF 需要先做文字识别）")
            continue

        chunks = []
        for p in pieces:
            # 向量化和关键词索引都带上“文档标题 + 小节标题”，让片段自带上下文
            context = f"{doc.title} {p.heading}".strip()
            chunks.append({
                "heading": p.heading,
                "text": p.text,
                "tokens": tokenize(f"{context}\n{p.text}"),
                "embed_text": f"{context}\n{p.text}",
                "embedding": None,
            })

        if embed:
            bs = max(1, int(ec.get("batch_size", 16)))
            try:
                for start in range(0, len(chunks), bs):
                    batch = chunks[start:start + bs]
                    vecs = embedder.embed([c["embed_text"] for c in batch])
                    for c, v in zip(batch, vecs):
                        c["embedding"] = v
            except ModelError as exc:
                store.bump_index_version()
                say(f"\n向量化失败，已停止：{exc}")
                say("可以先用 --no-embed 只建关键词索引，模型准备好后再运行一次即可补上向量。")
                raise SystemExit(1)

        store.replace_document(doc, chunks)
        kind = "updated" if doc.doc_id in known else "added"
        summary[kind] += 1
        summary["chunks"] += len(chunks)
        say(f"  [{'更新' if kind == 'updated' else '新增'}] {doc.doc_id}  《{doc.title}》  {len(chunks)} 个片段")

    for doc_id in set(known) - seen:
        if rebuild:
            continue
        store.delete_document(doc_id)
        summary["removed"] += 1
        say(f"  [删除] {doc_id}")

    if embed:
        store.set_meta("embedding_model", ec["model"])
    store.bump_index_version()

    stats = store.stats()
    say(
        f"\n完成：新增 {summary['added']}，更新 {summary['updated']}，未变 {summary['unchanged']}，"
        f"删除 {summary['removed']}，失败 {summary['failed']}。"
        f"当前共 {stats['documents']} 篇文档、{stats['chunks']} 个片段，其中 {stats['embedded']} 个已向量化。"
    )
    store.close()
    return {**summary, **stats}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="把文档目录里的文件入库建索引")
    parser.add_argument("--rebuild", action="store_true", help="清空后全部重建")
    parser.add_argument("--no-embed", action="store_true", help="只建关键词索引，不调用向量模型")
    parser.add_argument("--config", help="配置文件路径，默认用项目根目录的 config.yaml")
    args = parser.parse_args(argv)
    run(load_config(args.config), rebuild=args.rebuild, embed=not args.no_embed)


if __name__ == "__main__":
    main(sys.argv[1:])
