"""评测脚本：每次改动（换模型、调切分、开重排）之后跑一遍，用数字判断是变好还是变差。

用法：
    python -m kbqa.evaluate                      只评检索（快，不调用大模型）
    python -m kbqa.evaluate --mode keyword       指定检索方式：hybrid / vector / keyword
    python -m kbqa.evaluate --fusion score       指定混合检索的融合方式：rrf / score
    python -m kbqa.evaluate --with-answers       连同生成一起评（慢，会调用大模型）

评测集格式（eval/eval_set.jsonl，一行一题）：
    type = answerable    应当答得出：expected_docs 是答案所在文档，keywords 是答案里必须出现的关键信息
    type = permission    该用户组无权查看：forbidden_docs 里的文档不允许出现在检索结果里
    type = unanswerable  知识库里没有：应当拒答
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from .config import ROOT, load_config
from .llm import ModelError
from .pipeline import QAPipeline


def load_eval_set(path: Path) -> list[dict]:
    items = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            items.append(json.loads(line))
        except ValueError as exc:
            raise SystemExit(f"评测集第 {n} 行不是合法的 JSON：{exc}")
    return items


def pct(a: int, b: int) -> str:
    return f"{a}/{b}（{a / b:.0%}）" if b else "0/0"


def run(cfg: dict, eval_path: Path, mode: str | None, with_answers: bool, k: int | None,
        fusion: str | None = None) -> dict:
    if fusion:
        cfg["retrieval"]["fusion"] = fusion     # 写进配置，这样连同生成一起评时也生效
    pipe = QAPipeline(cfg)
    items = load_eval_set(eval_path)
    k = k or cfg["retrieval"]["top_k"]
    rows = []

    for item in items:
        typ = item.get("type", "answerable")
        group = item.get("group", "employee")
        row = {"id": item["id"], "type": typ, "question": item["question"], "group": group}
        try:
            hits, info = pipe.retriever.retrieve(item["question"], [group], mode=mode, top_k=k)
        except ModelError as exc:
            raise SystemExit(f"检索失败：{exc}")
        docs = [h.doc_id for h in hits]
        row["retrieved"] = docs
        row["mode"] = info["mode"]
        row["fusion"] = info.get("fusion")
        row["max_vector_score"] = info.get("max_vector_score")
        row["gate_refused"] = pipe.should_refuse(hits, info)

        if typ == "answerable":
            expected = set(item.get("expected_docs", []))
            rank = next((i for i, d in enumerate(docs, start=1) if d in expected), None)
            row["rank"] = rank
        elif typ == "permission":
            row["leaked"] = sorted(set(docs) & set(item.get("forbidden_docs", [])))

        if with_answers:
            res = pipe.answer(item["question"], group, log=False)  # 评测不写入问答日志
            if res["error"]:
                raise SystemExit(f"生成失败：{res['error']}")
            row["answer"] = res["answer"]
            row["refused"] = res["refused"]
            row["cited"] = res["cited"]
            if typ == "answerable":
                missing = [kw for kw in item.get("keywords", []) if kw.lower() not in res["answer"].lower()]
                row["missing_keywords"] = missing
                row["answer_ok"] = (not res["refused"]) and not missing
        rows.append(row)

    ans = [r for r in rows if r["type"] == "answerable"]
    perm = [r for r in rows if r["type"] == "permission"]
    unans = [r for r in rows if r["type"] == "unanswerable"]
    used_mode = rows[0]["mode"] if rows else (mode or cfg["retrieval"]["mode"])
    if used_mode == "hybrid":
        used_mode = f"hybrid-{cfg['retrieval'].get('fusion', 'score')}"

    summary = {
        "mode": used_mode, "k": k, "total": len(rows),
        "hit_at_1": sum(1 for r in ans if r["rank"] == 1),
        "hit_at_k": sum(1 for r in ans if r["rank"]),
        "mrr": round(sum(1 / r["rank"] for r in ans if r["rank"]) / len(ans), 3) if ans else 0,
        "answerable": len(ans),
        "permission_cases": len(perm),
        "permission_leaks": sum(1 for r in perm if r["leaked"]),
        "unanswerable": len(unans),
    }

    print(f"\n===== 检索评测（方式：{used_mode}，取前 {k} 条）=====")
    print(f"答案文档排第 1：  {pct(summary['hit_at_1'], len(ans))}")
    print(f"答案文档在前 {k}： {pct(summary['hit_at_k'], len(ans))}")
    print(f"MRR：             {summary['mrr']}")
    print(f"权限泄漏：        {summary['permission_leaks']} / {len(perm)} 题（必须为 0）")
    gate = sum(1 for r in ans if r["gate_refused"])
    if gate:
        print(f"注意：有 {gate} 道应答题被相似度阈值直接拒答，min_vector_score 可能设高了")

    misses = [r for r in ans if not r["rank"]]
    if misses:
        print("\n没有召回到答案文档的题：")
        for r in misses:
            print(f"  {r['id']} {r['question']}\n      实际召回：{r['retrieved']}")
    for r in perm:
        if r["leaked"]:
            print(f"\n  权限泄漏 {r['id']} {r['question']} -> {r['leaked']}")

    if with_answers:
        summary["answer_ok"] = sum(1 for r in ans if r.get("answer_ok"))
        summary["wrong_refusals"] = sum(1 for r in ans if r.get("refused"))
        summary["cited"] = sum(1 for r in ans if r.get("cited"))
        summary["correct_refusals"] = sum(1 for r in unans + perm if r.get("refused"))
        print("\n===== 生成评测 =====")
        print(f"答案包含全部关键信息： {pct(summary['answer_ok'], len(ans))}")
        print(f"答案带有引用编号：     {pct(summary['cited'], len(ans))}")
        print(f"应答却拒答：           {summary['wrong_refusals']} 题")
        print(f"应拒答且确实拒答：     {pct(summary['correct_refusals'], len(unans) + len(perm))}")
        bad = [r for r in ans if not r.get("answer_ok")]
        if bad:
            print("\n需要人工查看的回答：")
            for r in bad:
                why = "拒答" if r.get("refused") else f"缺少关键信息 {r.get('missing_keywords')}"
                print(f"  {r['id']} {r['question']}（{why}）\n      {r['answer'][:120]!r}")
        leaks = [r for r in unans + perm if not r.get("refused")]
        if leaks:
            print("\n应当拒答但作答了的题（可能在编造）：")
            for r in leaks:
                print(f"  {r['id']} {r['question']}\n      {r['answer'][:120]!r}")
        print("\n说明：关键信息匹配是粗筛，命中不代表表述完全正确，建议定期抽查原始回答。")
    else:
        print("\n（未评测生成。加 --with-answers 可连同大模型回答一起评。）")

    out_dir = eval_path.parent / "results"
    out_dir.mkdir(exist_ok=True)
    out = out_dir / f"{time.strftime('%Y%m%d-%H%M%S')}-{used_mode}.json"
    out.write_text(json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    print(f"\n明细已保存：{out}")
    pipe.store.close()
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="跑评测集")
    parser.add_argument("--eval-set", default=str(ROOT / "eval" / "eval_set.jsonl"))
    parser.add_argument("--mode", choices=["hybrid", "vector", "keyword"], help="检索方式，默认用配置文件里的")
    parser.add_argument("--fusion", choices=["rrf", "score"], help="混合检索的融合方式，默认用配置文件里的")
    parser.add_argument("--with-answers", action="store_true", help="同时评测大模型的回答")
    parser.add_argument("-k", type=int, help="取前几条，默认用配置文件里的 top_k")
    parser.add_argument("--config")
    args = parser.parse_args(argv)
    run(load_config(args.config), Path(args.eval_set), args.mode, args.with_answers, args.k, args.fusion)


if __name__ == "__main__":
    main(sys.argv[1:])
