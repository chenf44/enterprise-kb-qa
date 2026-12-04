"""OpenAI 兼容接口的最小客户端：对话（含流式）、向量化、重排。

只依赖 httpx，不绑定任何一家厂商的 SDK。Ollama、vLLM、Xinference、公司内部模型网关、
各家商用 API 只要兼容 /chat/completions 和 /embeddings 就能直接用。
"""
from __future__ import annotations

import json
import re
from typing import Iterator
from urllib.parse import urlparse

import httpx
import numpy as np


class ModelError(RuntimeError):
    """模型服务调用失败，message 是可以直接展示给使用者的中文说明。"""


_THINK = re.compile(r"<think>.*?</think>", re.S)


def strip_think(text: str) -> str:
    """去掉推理模型输出的思考过程。"""
    return _THINK.sub("", text).strip()


class ThinkFilter:
    """流式输出时过滤 <think>…</think>，标签可能被拆在两个数据块里。"""

    OPEN, CLOSE = "<think>", "</think>"

    def __init__(self) -> None:
        self.buf = ""
        self.in_think = False

    def feed(self, piece: str) -> str:
        self.buf += piece
        out = ""
        while True:
            if self.in_think:
                i = self.buf.find(self.CLOSE)
                if i < 0:
                    self.buf = self.buf[-(len(self.CLOSE) - 1):]
                    return out
                self.buf = self.buf[i + len(self.CLOSE):]
                self.in_think = False
            else:
                i = self.buf.find(self.OPEN)
                if i >= 0:
                    out += self.buf[:i]
                    self.buf = self.buf[i + len(self.OPEN):]
                    self.in_think = True
                    continue
                keep = 0
                for n in range(min(len(self.OPEN) - 1, len(self.buf)), 0, -1):
                    if self.OPEN.startswith(self.buf[-n:]):
                        keep = n
                        break
                cut = len(self.buf) - keep
                out += self.buf[:cut]
                self.buf = self.buf[cut:]
                return out

    def flush(self) -> str:
        out = "" if self.in_think else self.buf
        self.buf = ""
        return out


class OpenAICompatClient:
    def __init__(self, base_url: str, api_key: str = "", model: str = "", timeout: float = 180):
        self.base_url = (base_url or "").rstrip("/")
        self.model = model
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        # 访问本机服务时不走系统代理：公司电脑常设了 HTTP_PROXY，会把 localhost 的请求也转给代理而失败
        host = urlparse(self.base_url).hostname or ""
        local = host in ("localhost", "127.0.0.1", "::1")
        self._client = httpx.Client(headers=headers, timeout=httpx.Timeout(timeout, connect=10),
                                    trust_env=not local)

    # ---------- 错误处理 ----------
    def _fail(self, exc: Exception, what: str) -> ModelError:
        if isinstance(exc, httpx.ConnectError):
            return ModelError(
                f"连不上模型服务 {self.base_url}（{what}）。"
                "如果用的是本地 Ollama，请确认它已经启动；否则检查 config.yaml 里的 base_url。"
            )
        if isinstance(exc, httpx.TimeoutException):
            return ModelError(
                f"模型服务响应超时（{what}，模型 {self.model}）。"
                "本地模型第一次加载较慢，可以重试，或调大 config.yaml 里的 timeout。"
            )
        if isinstance(exc, httpx.HTTPStatusError):
            try:
                exc.response.read()
                body = exc.response.text[:300]
            except Exception:
                body = ""
            hint = ""
            if exc.response.status_code == 404:
                hint = f" 可能是模型还没有下载，本地 Ollama 请先执行：ollama pull {self.model}"
            elif exc.response.status_code in (401, 403):
                hint = " 请检查 api_key 是否正确。"
            return ModelError(
                f"模型服务返回错误 {exc.response.status_code}（{what}，模型 {self.model}）。{hint} {body}".strip()
            )
        return ModelError(f"调用模型服务失败（{what}）：{exc}")

    # ---------- 向量化 ----------
    def embed(self, texts: list[str]) -> np.ndarray:
        try:
            resp = self._client.post(
                f"{self.base_url}/embeddings", json={"model": self.model, "input": texts}
            )
            resp.raise_for_status()
            data = sorted(resp.json()["data"], key=lambda d: d.get("index", 0))
        except (httpx.HTTPError, KeyError, ValueError) as exc:
            raise self._fail(exc, "向量化") from exc
        if len(data) != len(texts):
            raise ModelError(f"向量化返回的数量不对：发送 {len(texts)} 条，收到 {len(data)} 条。")
        vecs = np.asarray([d["embedding"] for d in data], dtype=np.float32)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return vecs / norms   # 归一化后，点积就是余弦相似度

    # ---------- 对话 ----------
    def chat(self, messages: list[dict], temperature: float = 0.1) -> str:
        try:
            resp = self._client.post(
                f"{self.base_url}/chat/completions",
                json={"model": self.model, "messages": messages,
                      "temperature": temperature, "stream": False},
            )
            resp.raise_for_status()
            content = resp.json()["choices"][0]["message"].get("content") or ""
        except (httpx.HTTPError, KeyError, IndexError, ValueError) as exc:
            raise self._fail(exc, "生成") from exc
        return strip_think(content)

    def chat_stream(self, messages: list[dict], temperature: float = 0.1) -> Iterator[str]:
        flt = ThinkFilter()
        try:
            with self._client.stream(
                "POST",
                f"{self.base_url}/chat/completions",
                json={"model": self.model, "messages": messages,
                      "temperature": temperature, "stream": True},
            ) as resp:
                if resp.status_code >= 400:
                    resp.read()   # 流式响应要先读完，报错时才拿得到服务端的说明
                resp.raise_for_status()
                for line in resp.iter_lines():
                    if not line.startswith("data:"):
                        continue
                    payload = line[5:].strip()
                    if payload == "[DONE]":
                        break
                    try:
                        choices = json.loads(payload).get("choices") or []
                    except ValueError:
                        continue
                    if not choices:
                        continue
                    piece = (choices[0].get("delta") or {}).get("content") or ""
                    if piece:
                        out = flt.feed(piece)
                        if out:
                            yield out
        except httpx.HTTPError as exc:
            raise self._fail(exc, "生成") from exc
        tail = flt.flush()
        if tail:
            yield tail

    # ---------- 重排（Jina / Cohere 风格的 /rerank 接口） ----------
    def rerank(self, query: str, documents: list[str]) -> list[tuple[int, float]]:
        try:
            resp = self._client.post(
                f"{self.base_url}/rerank",
                json={"model": self.model, "query": query, "documents": documents,
                      "top_n": len(documents)},
            )
            resp.raise_for_status()
            results = resp.json()["results"]
            return [(int(r["index"]), float(r.get("relevance_score", r.get("score", 0.0))))
                    for r in results]
        except (httpx.HTTPError, KeyError, ValueError, TypeError) as exc:
            raise self._fail(exc, "重排") from exc
