"""网页与接口服务。

启动：python -m kbqa.server      然后浏览器打开 http://127.0.0.1:8000

接口（以后接飞书机器人时复用这些）：
    POST /api/ask        流式问答，返回逐行 JSON（NDJSON）
    POST /api/ask_sync   一次性返回完整结果
    POST /api/feedback   点赞 / 点踩
    GET  /api/gaps       待补充清单（答不上来的 + 被点踩的）
    GET  /api/meta       用户组、模型、索引规模
"""
from __future__ import annotations

import json
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from .config import load_config
from .pipeline import QAPipeline

STATIC = Path(__file__).parent / "static"


class Turn(BaseModel):
    q: str = ""
    a: str = ""


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    group: str = "employee"
    history: list[Turn] = Field(default_factory=list, max_length=20)


class FeedbackRequest(BaseModel):
    log_id: int
    rating: int
    comment: str = Field(default="", max_length=1000)


def create_app(cfg: dict | None = None) -> FastAPI:
    cfg = cfg or load_config()
    state: dict = {}

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        state["pipe"] = QAPipeline(cfg)
        yield
        state["pipe"].store.close()

    app = FastAPI(title="企业知识库问答", lifespan=lifespan)

    def pipe() -> QAPipeline:
        return state["pipe"]

    def check(req: AskRequest) -> None:
        # 演示版由页面选择用户组。正式使用时，用户组必须来自登录身份（SSO / 飞书），
        # 不能相信前端传来的值，否则任何人都能把自己改成 it 组。
        if req.group not in cfg["groups"]:
            raise HTTPException(400, f"未知的用户组：{req.group}")
        if not req.question.strip():
            raise HTTPException(400, "问题不能为空")

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/api/meta")
    def meta():
        return {
            "groups": cfg["groups"],
            "llm_model": cfg["llm"]["model"],
            "embedding_model": cfg["embedding"]["model"],
            "retrieval_mode": cfg["retrieval"]["mode"],
            "rerank_mode": cfg["rerank"]["mode"],
            **pipe().store.stats(),
        }

    @app.post("/api/ask")
    def ask(req: AskRequest):
        check(req)
        history = [t.model_dump() for t in req.history]

        def gen():
            try:
                for ev in pipe().answer_stream(req.question, req.group, history):
                    yield json.dumps(ev, ensure_ascii=False) + "\n"
            except Exception as exc:  # 兜底：把意外错误告诉页面，而不是让连接直接断掉
                yield json.dumps({"type": "error", "message": f"服务内部错误：{exc}"},
                                 ensure_ascii=False) + "\n"

        return StreamingResponse(gen(), media_type="application/x-ndjson",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    @app.post("/api/ask_sync")
    def ask_sync(req: AskRequest):
        check(req)
        res = pipe().answer(req.question, req.group, [t.model_dump() for t in req.history])
        if res["error"]:
            raise HTTPException(502, res["error"])
        return res

    @app.post("/api/feedback")
    def feedback(req: FeedbackRequest):
        if req.rating not in (1, -1):
            raise HTTPException(400, "rating 只能是 1 或 -1")
        if not pipe().store.add_feedback(req.log_id, req.rating, req.comment):
            raise HTTPException(404, "找不到这条问答记录")
        return {"ok": True}

    @app.get("/api/gaps")
    def gaps(limit: int = 100):
        return {"items": pipe().store.gaps(max(1, min(limit, 500)))}

    return app


def main() -> None:
    cfg = load_config()
    uvicorn.run(create_app(cfg), host=cfg["server"]["host"], port=int(cfg["server"]["port"]))


if __name__ == "__main__":
    main()
