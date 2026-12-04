"""检索诊断：只做检索、不调用大模型，看一个问题在两路检索和融合后各排出了什么。

回答不对时先用它定位：是没检索到，还是检索到了但排在后面，还是检索对了但大模型没答好。

    python -m kbqa.search "公司电脑丢了要怎么处理？"
    python -m kbqa.search "堡垒机应急账号怎么启用？" --group it
    python -m kbqa.search "…" --fusion score
"""
from __future__ import annotations

import argparse

from .config import load_config
from .llm import ModelError
from .pipeline import QAPipeline


def show(title: str, hits) -> None:
    print(f"\n{title}")
    if not hits:
        print("  （无结果）")
    for n, h in enumerate(hits, start=1):
        vec = "  -  " if h.vector_score is None else f"{h.vector_score:.3f}"
        kw = "  -  " if h.keyword_score is None else f"{h.keyword_score:5.2f}"
        where = h.doc_id + (f" › {h.heading}" if h.heading else "")
        print(f"  {n:>2}. 向量 {vec} | 关键词 {kw} | {where}")


def main() -> None:
    parser = argparse.ArgumentParser(description="检索诊断（不调用大模型）")
    parser.add_argument("question")
    parser.add_argument("--group", default="employee", help="以哪个用户组的身份检索")
    parser.add_argument("--fusion", choices=["rrf", "score"], help="混合检索的融合方式")
    parser.add_argument("-k", type=int, default=5, help="每个列表显示前几条")
    args = parser.parse_args()

    cfg = load_config()
    if args.group not in cfg["groups"]:
        raise SystemExit(f"未知的用户组：{args.group}，可选：{list(cfg['groups'])}")
    pipe = QAPipeline(cfg)
    try:
        for mode, title in (("vector", "只用向量检索"), ("keyword", "只用关键词检索")):
            hits, info = pipe.retriever.retrieve(args.question, [args.group], mode=mode, top_k=args.k)
            show(title + ("" if info["mode"] == mode else "（索引里没有向量，已退回关键词）"), hits)
        hits, info = pipe.retriever.retrieve(args.question, [args.group], mode="hybrid",
                                             top_k=args.k, fusion=args.fusion)
    except ModelError as exc:
        raise SystemExit(f"检索失败：{exc}")
    show(f"混合检索（融合方式：{info.get('fusion')}）—— 实际送给大模型的就是这几条", hits)
    best = info.get("max_vector_score")
    threshold = cfg["retrieval"].get("min_vector_score") or 0
    if best is not None:
        verdict = "会被直接拒答" if pipe.should_refuse(hits, info) else "不会被阈值拦截"
        print(f"\n最高向量相似度 {best:.3f}，拒答阈值 {threshold}：{verdict}")
    for note in info.get("notes", []):
        print("提示：", note)
    pipe.store.close()


if __name__ == "__main__":
    main()
