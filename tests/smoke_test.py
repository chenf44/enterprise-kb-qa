"""冒烟测试：不依赖任何真实模型，几十秒内确认整条链路没有坏。

    python tests/smoke_test.py

它会自己启动模拟模型服务，用临时数据库完成：入库 -> 增量入库 -> 检索 -> 权限 -> 问答 -> 网页接口 -> 反馈。
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import httpx  # noqa: E402
import uvicorn  # noqa: E402

MOCK_PORT = 11517
passed = 0


def check(name: str, cond: bool, detail: str = "") -> None:
    global passed
    if not cond:
        print(f"  [失败] {name} {detail}")
        raise SystemExit(1)
    passed += 1
    print(f"  [通过] {name}")


def start_mock() -> None:
    import mock_server
    server = uvicorn.Server(uvicorn.Config(mock_server.app, host="127.0.0.1", port=MOCK_PORT,
                                           log_level="error"))
    threading.Thread(target=server.run, daemon=True).start()
    for _ in range(100):
        try:
            httpx.post(f"http://127.0.0.1:{MOCK_PORT}/v1/embeddings",
                       json={"model": "m", "input": ["hi"]}, timeout=1, trust_env=False)
            return
        except httpx.HTTPError:
            time.sleep(0.1)
    raise SystemExit("模拟模型服务没有启动成功")


def main() -> None:
    start_mock()
    tmp = Path(tempfile.mkdtemp(prefix="kbqa-smoke-"))
    base = f"http://127.0.0.1:{MOCK_PORT}/v1"
    for sec in ("LLM", "EMBEDDING"):
        os.environ[f"KBQA_{sec}_BASE_URL"] = base
        os.environ[f"KBQA_{sec}_MODEL"] = "mock"
    os.environ["KBQA_DB_PATH"] = str(tmp / "kb.sqlite")

    from kbqa import ingest
    from kbqa.chunker import split_markdown
    from kbqa.config import load_config
    from kbqa.llm import ThinkFilter
    from kbqa.pipeline import REFUSAL, QAPipeline
    from kbqa.server import create_app

    cfg = load_config()
    cfg["retrieval"]["min_vector_score"] = 0   # 模拟向量的相似度没有参考意义，这里关掉阈值

    print("切分")
    chunks = split_markdown("# 文档\n\n前言\n\n## 一\n\n内容一\n\n### 细节\n\n内容二\n\n## 二\n\n" + "长" * 2000,
                            max_chars=800, overlap=100, doc_title="文档")
    check("按标题切分并记录标题路径", [c.heading for c in chunks[:3]] == ["", "一", "一 > 细节"])
    check("超长段落被切开且不超过上限", len(chunks) > 4 and all(len(c.text) <= 800 for c in chunks))

    print("流式过滤思考内容")
    f = ThinkFilter()
    out = "".join(f.feed(p) for p in ["你好<th", "ink>内部思考</thi", "nk>世界"]) + f.flush()
    check("跨数据块的 <think> 被去掉", out == "你好世界", repr(out))

    print("入库")
    s1 = ingest.run(cfg, verbose=False)
    check("示例文档全部入库并向量化", s1["documents"] == 10 and s1["embedded"] == s1["chunks"] > 30, str(s1))
    s2 = ingest.run(cfg, verbose=False)
    check("再次入库时未改动的文件被跳过", s2["unchanged"] == 10 and s2["added"] == s2["updated"] == 0, str(s2))

    print("检索与权限")
    pipe = QAPipeline(cfg)
    for mode in ("keyword", "vector", "hybrid"):
        hits, _ = pipe.retriever.retrieve("VPN 连接报错 691 怎么办", ["employee"], mode=mode)
        check(f"{mode} 检索命中 VPN 文档", bool(hits) and hits[0].doc_id == "vpn-guide.md",
              str([h.doc_id for h in hits]))
    hits, _ = pipe.retriever.retrieve("堡垒机应急账号怎么启用", ["employee"])
    check("普通员工检索不到受限文档", all(h.doc_id != "prod-incident-runbook.md" for h in hits))
    hits, _ = pipe.retriever.retrieve("堡垒机应急账号怎么启用", ["it"])
    check("IT 运维可以检索到受限文档", bool(hits) and hits[0].doc_id == "prod-incident-runbook.md")

    print("问答")
    res = pipe.answer("密码多久过期？", "employee")
    check("生成回答并带引用", res["error"] is None and res["cited"] == [1] and res["sources"], str(res)[:200])
    res2 = pipe.answer("那输错几次会锁定？", "employee", history=[{"q": "密码多久过期？", "a": res["answer"]}])
    check("多轮追问可用", res2["error"] is None and bool(res2["answer"]))
    cfg_strict = json.loads(json.dumps(cfg))
    cfg_strict["retrieval"]["min_vector_score"] = 0.99
    strict = QAPipeline(cfg_strict)
    res3 = strict.answer("公司食堂几点开饭？", "employee")
    check("相似度低于阈值时拒答且不给来源", res3["refused"] and res3["answer"] == REFUSAL and not res3["sources"])
    strict.store.close()

    print("融合方式")
    from kbqa.retriever import fuse
    # 复现真实模型下遇到的问题（见项目日志 Q4）：目标片段向量排第 1，但关键词一路没有它
    target = 0
    vec = [(target, 0.696)] + [(i, 0.63 - 0.01 * i) for i in range(1, 20)]
    kw = [(i, 4.0 - 0.1 * i) for i in range(1, 21)]
    rrf = fuse(kw, vec, "rrf")
    rank_rrf = sorted(rrf, key=lambda i: -rrf[i]).index(target) + 1
    sc = fuse(kw, vec, "score", kw_max=25.0)
    rank_sc = sorted(sc, key=lambda i: -sc[i]).index(target) + 1
    check("RRF 下该片段被挤出前 5（问题可复现）", rank_rrf > 5, f"名次 {rank_rrf}")
    check("分数融合下该片段排第 1", rank_sc == 1, f"名次 {rank_sc}")
    strong = fuse([(7, 20.0), (8, 3.0)], [(8, 0.60), (9, 0.58), (7, 0.57), (10, 0.50)], "score", kw_max=25.0)
    check("分数融合下，关键词强命中仍然能把片段提上来", max(strong, key=strong.get) == 7, str(dict(strong)))
    hits, info = pipe.retriever.retrieve("VPN 连接报错 691 怎么办", ["employee"], fusion="score")
    check("分数融合可用", info["fusion"] == "score" and hits[0].doc_id == "vpn-guide.md", str(info))

    print("重排")
    for mode in ("llm", "api"):
        c = json.loads(json.dumps(cfg))
        c["rerank"].update(mode=mode, base_url=base, model="mock")
        p = QAPipeline(c)
        hits, info = p.retriever.retrieve("VPN 连接报错 691 怎么办", ["employee"])
        check(f"重排（{mode}）可用", info.get("reranked") == mode and bool(hits), str(info))
        p.store.close()

    print("模型服务不可用时的表现")
    c = json.loads(json.dumps(cfg))
    c["llm"]["base_url"] = "http://127.0.0.1:9/v1"
    p = QAPipeline(c)
    res4 = p.answer("密码多久过期？", "employee")
    check("给出可读的错误提示而不是崩溃", bool(res4["error"]) and "连不上模型服务" in res4["error"], str(res4["error"]))
    p.store.close()

    print("网页接口")
    from fastapi.testclient import TestClient
    with TestClient(create_app(cfg)) as client:
        check("首页可访问", client.get("/").status_code == 200)
        meta = client.get("/api/meta").json()
        check("元信息接口", meta["documents"] == 10 and "employee" in meta["groups"])
        with client.stream("POST", "/api/ask", json={"question": "忘记密码怎么重置？", "group": "employee"}) as r:
            events = [json.loads(line) for line in r.iter_lines() if line.strip()]
        types = [e["type"] for e in events]
        if "error" in types:
            print("    ", events)
        check("流式问答事件顺序正确", types[0] == "sources" and types[-1] == "done" and "token" in types, str(types))
        log_id = events[-1]["log_id"]
        check("未知用户组被拒绝", client.post("/api/ask", json={"question": "x", "group": "root"}).status_code == 400)
        check("点踩反馈", client.post("/api/feedback", json={"log_id": log_id, "rating": -1,
                                                           "comment": "不够具体"}).status_code == 200)
        gaps = client.get("/api/gaps").json()["items"]
        check("被点踩的回答进入待补充清单", any(g["id"] == log_id and g["rating"] == -1 for g in gaps))
        check("不存在的记录返回 404", client.post("/api/feedback", json={"log_id": 999999, "rating": 1}).status_code == 404)
    pipe.store.close()

    print(f"\n全部通过（{passed} 项）。")


if __name__ == "__main__":
    main()
