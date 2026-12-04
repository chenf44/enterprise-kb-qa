"""模拟的模型服务（OpenAI 兼容接口），用来在没有任何真实模型的情况下把整条链路跑通。

它不是大模型：向量是按词做哈希得到的，回答是把第一条资料的开头原样贴出来。
只用于验证“代码能跑通”，不能用来判断回答质量。

    python tests/mock_server.py --port 11500
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
import warnings

import numpy as np
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    import jieba

jieba.setLogLevel(60)
DIM = 384
app = FastAPI()


def fake_embedding(text: str) -> list[float]:
    vec = np.zeros(DIM, dtype=np.float32)
    for tok in jieba.cut_for_search(text.lower()):
        tok = tok.strip()
        if not tok or not re.search(r"[0-9a-z一-鿿]", tok):
            continue
        h = int.from_bytes(hashlib.md5(tok.encode("utf-8")).digest()[:8], "little")
        vec[h % DIM] += 1.0 if (h >> 32) % 2 else -1.0
    norm = float(np.linalg.norm(vec))
    return (vec / norm if norm else vec).tolist()


def fake_reply(messages: list[dict]) -> str:
    system = next((m["content"] for m in messages if m["role"] == "system"), "")
    user = messages[-1]["content"]
    if "改写" in system:
        return user.rsplit("最新问题：", 1)[-1].strip()
    if "排序器" in system:
        n = len(re.findall(r"^\[\d+\]", user, re.M))
        return ",".join(str(i) for i in range(1, n + 1))
    m = re.search(r"【资料】\n\[1\][^\n]*\n(.+?)(?:\n\n\[2\]|\n\n【问题】)", user, re.S)
    if not m:
        return "根据现有知识库，我无法回答这个问题。"
    return "（模拟回答，仅用于验证流程）" + m.group(1).strip()[:120] + " [1]"


@app.post("/v1/embeddings")
async def embeddings(req: Request):
    body = await req.json()
    inputs = body["input"] if isinstance(body["input"], list) else [body["input"]]
    return {
        "object": "list", "model": body.get("model", "mock"),
        "data": [{"object": "embedding", "index": i, "embedding": fake_embedding(t)}
                 for i, t in enumerate(inputs)],
    }


@app.post("/v1/chat/completions")
async def chat(req: Request):
    body = await req.json()
    text = fake_reply(body["messages"])
    if not body.get("stream"):
        return {"id": "mock", "object": "chat.completion", "model": body.get("model", "mock"),
                "choices": [{"index": 0, "finish_reason": "stop",
                             "message": {"role": "assistant", "content": text}}]}

    def gen():
        for i in range(0, len(text), 6):
            chunk = {"id": "mock", "object": "chat.completion.chunk",
                     "choices": [{"index": 0, "delta": {"content": text[i:i + 6]}}]}
            yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
            time.sleep(0.01)
        yield "data: [DONE]\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream")


@app.post("/v1/rerank")
async def rerank(req: Request):
    body = await req.json()
    q = np.asarray(fake_embedding(body["query"]))
    scores = [float(q @ np.asarray(fake_embedding(d))) for d in body["documents"]]
    order = sorted(range(len(scores)), key=lambda i: -scores[i])
    return JSONResponse({"results": [{"index": i, "relevance_score": scores[i]} for i in order]})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=11500)
    args = parser.parse_args()
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")
