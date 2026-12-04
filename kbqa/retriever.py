"""检索：权限过滤 -> 关键词(BM25) + 向量 两路召回 -> 融合（RRF 或分数融合）-> 可选重排 -> 取前 K 条。

权限过滤放在最前面：没有权限的片段根本不参与打分，也就不可能进入大模型的上下文。
"""
from __future__ import annotations

import json
import math
import re
import threading
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass

import numpy as np

from .llm import ModelError, OpenAICompatClient
from .store import Store
from .text import tokenize


@dataclass
class Hit:
    chunk_id: int
    doc_id: str
    title: str
    heading: str
    text: str
    owner: str
    updated: str
    score: float                      # 融合后的分数（只用于排序，不同问题之间不可比）
    vector_score: float | None = None  # 余弦相似度
    keyword_score: float | None = None  # BM25 分数

    def to_dict(self) -> dict:
        return asdict(self)


class Index:
    """把全部片段读进内存。几万个片段以内，暴力计算比引入一套向量数据库更简单可靠。"""

    def __init__(self, store: Store):
        self.store = store
        self.version: str | None = None
        self.load()

    def load(self) -> None:
        rows = self.store.all_chunks()
        self.version = self.store.get_meta("index_version")
        self.rows = rows
        self.access = [frozenset(json.loads(r["access"])) for r in rows]

        # ---- 向量 ----
        self.emb: np.ndarray | None = None
        if rows and all(r["embedding"] is not None for r in rows):
            vecs = [np.frombuffer(r["embedding"], dtype=np.float32) for r in rows]
            if len({v.shape[0] for v in vecs}) == 1:
                self.emb = np.vstack(vecs)

        # ---- BM25 倒排 ----
        # 标题和小节标题也参与关键词匹配：很多问题的关键词只出现在标题里
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self.doc_len = np.zeros(len(rows), dtype=np.float32)
        for i, r in enumerate(rows):
            toks = r["tokens"].split()
            self.doc_len[i] = len(toks)
            for term, tf in Counter(toks).items():
                self.postings[term].append((i, tf))
        self.avg_len = float(self.doc_len.mean()) if len(rows) else 0.0
        n = len(rows)
        self.idf = {
            term: math.log(1 + (n - len(plist) + 0.5) / (len(plist) + 0.5))
            for term, plist in self.postings.items()
        }

    def allowed_mask(self, groups: list[str]) -> np.ndarray:
        gs = set(groups)
        return np.fromiter(
            (("all" in acc) or bool(acc & gs) for acc in self.access),
            dtype=bool, count=len(self.access),
        )

    def keyword_search(self, query: str, mask: np.ndarray, n: int,
                       k1: float = 1.5, b: float = 0.75) -> list[tuple[int, float]]:
        scores: dict[int, float] = defaultdict(float)
        for term in set(tokenize(query)):
            idf = self.idf.get(term)
            if idf is None:
                continue
            for i, tf in self.postings[term]:
                if not mask[i]:
                    continue
                denom = tf + k1 * (1 - b + b * float(self.doc_len[i]) / (self.avg_len or 1.0))
                scores[i] += idf * tf * (k1 + 1) / denom
        return [(i, float(sc)) for i, sc in sorted(scores.items(), key=lambda kv: -kv[1])[:n]]

    def keyword_upper_bound(self, query: str, k1: float = 1.5) -> float:
        """这个问题在 BM25 下理论上能拿到的最高分，用来把关键词分数换算成 0~1。

        问题里的词如果在知识库里一次都没出现过，按最稀有的词计入上限：它多半正是问题的核心
        （例如问“电脑丢了”，文档里写的是“丢失”），核心词没命中，这次关键词匹配就该打折。
        """
        terms = set(tokenize(query))
        oov_idf = math.log(1 + (len(self.rows) + 0.5) / 0.5)
        return sum(self.idf.get(t, oov_idf) for t in terms) * (k1 + 1)

    def vector_search(self, qvec: np.ndarray, mask: np.ndarray, n: int) -> list[tuple[int, float]]:
        if self.emb is None or not mask.any():
            return []
        sims = self.emb @ qvec
        sims = np.where(mask, sims, -np.inf)
        order = np.argsort(-sims)[:n]
        return [(int(i), float(sims[i])) for i in order if np.isfinite(sims[i])]


def fuse(kw: list[tuple[int, float]], vec: list[tuple[int, float]], fusion: str, *,
         rrf_k: int = 60, vector_weight: float = 0.5, kw_max: float = 1.0) -> dict[int, float]:
    """把关键词和向量两路结果合并成一个分数。kw / vec 都是按分数从高到低排好的 (片段序号, 分数)。"""
    fused: dict[int, float] = defaultdict(float)
    if fusion == "score":
        # 分数融合：两路分数各自换算到 0~1 后加权相加。
        # 向量分数按候选里的最高、最低做归一化；关键词分数除以该问题的理论满分，
        # 所以只碰上“公司”“处理”这类常见词的弱匹配，换算后分数很低，压不过语义上最接近的片段。
        if vec:
            v_hi, v_lo = vec[0][1], vec[-1][1]
            span = (v_hi - v_lo) or 1.0
            for i, sc in vec:
                fused[i] += vector_weight * ((sc - v_lo) / span if len(vec) > 1 else 1.0)
        for i, sc in kw:
            fused[i] += (1 - vector_weight) * min(1.0, sc / (kw_max or 1.0))
    else:
        # RRF 融合：只看名次不看分数。
        # 已知问题：同时出现在两路里的片段，哪怕两边名次都靠后，也会排到“只在一路里排第一”的片段前面。
        for ranked in (kw, vec):
            for rank, (i, _) in enumerate(ranked, start=1):
                fused[i] += 1.0 / (rrf_k + rank)
    return fused


class Retriever:
    def __init__(self, cfg: dict, store: Store, embedder: OpenAICompatClient | None,
                 llm: OpenAICompatClient | None = None):
        self.cfg = cfg
        self.store = store
        self.index = Index(store)
        self._reload_lock = threading.Lock()
        self.embedder = embedder
        self.llm = llm
        self.reranker: OpenAICompatClient | None = None
        rr = cfg["rerank"]
        if rr["mode"] == "api" and rr.get("base_url"):
            self.reranker = OpenAICompatClient(rr["base_url"], rr.get("api_key", ""), rr.get("model", ""))

    def current_index(self) -> Index:
        """入库脚本更新索引后，这里会发现版本号变了并重新加载；整体替换对象，不影响进行中的请求。"""
        if self.store.get_meta("index_version") != self.index.version:
            with self._reload_lock:
                if self.store.get_meta("index_version") != self.index.version:
                    self.index = Index(self.store)
        return self.index

    def retrieve(self, query: str, groups: list[str], mode: str | None = None,
                 top_k: int | None = None, fusion: str | None = None) -> tuple[list[Hit], dict]:
        idx = self.current_index()
        rcfg = self.cfg["retrieval"]
        mode = mode or rcfg["mode"]
        top_k = top_k or rcfg["top_k"]
        n_cand = rcfg["candidates"]
        info: dict = {"mode": mode, "max_vector_score": None, "notes": []}

        if not idx.rows:
            info["notes"].append("索引为空，请先运行 python -m kbqa.ingest")
            return [], info

        mask = idx.allowed_mask(groups)

        if mode in ("hybrid", "vector") and (idx.emb is None or self.embedder is None):
            info["notes"].append("索引里没有向量，本次只用关键词检索")
            mode = info["mode"] = "keyword"

        kw: list[tuple[int, float]] = []
        vec: list[tuple[int, float]] = []
        if mode in ("hybrid", "keyword"):
            kw = idx.keyword_search(query, mask, n_cand)
        if mode in ("hybrid", "vector"):
            qvec = self.embedder.embed([query])[0]
            if qvec.shape[0] != idx.emb.shape[1]:
                raise ModelError(
                    "向量维度和索引不一致，多半是换过向量模型。请重建索引：python -m kbqa.ingest --rebuild"
                )
            vec = idx.vector_search(qvec, mask, n_cand)
            info["max_vector_score"] = vec[0][1] if vec else 0.0

        kw_scores, vec_scores = dict(kw), dict(vec)
        info["keyword_candidates"], info["vector_candidates"] = len(kw), len(vec)
        fusion = fusion or rcfg.get("fusion", "score")
        if not kw or not vec:
            fusion = "single"      # 只有一路有结果，直接用那一路的顺序
        info["fusion"] = fusion
        fused = fuse(kw, vec, fusion, rrf_k=rcfg["rrf_k"],
                     vector_weight=float(rcfg.get("vector_weight", 0.5)),
                     kw_max=idx.keyword_upper_bound(query))
        order = sorted(fused, key=lambda i: -fused[i])

        hits = [
            Hit(
                chunk_id=idx.rows[i]["id"], doc_id=idx.rows[i]["doc_id"], title=idx.rows[i]["title"],
                heading=idx.rows[i]["heading"] or "", text=idx.rows[i]["text"],
                owner=idx.rows[i]["owner"] or "", updated=idx.rows[i]["updated"] or "",
                score=fused[i], vector_score=vec_scores.get(i), keyword_score=kw_scores.get(i),
            )
            for i in order
        ]

        rr_mode = self.cfg["rerank"]["mode"]
        if rr_mode != "none" and len(hits) > 1:
            n_rr = self.cfg["rerank"].get("candidates", 10)
            try:
                hits = self._rerank(query, hits[:n_rr], rr_mode) + hits[n_rr:]
                info["reranked"] = rr_mode
            except ModelError as exc:
                # 重排失败不应该让整个问答失败，退回融合排序
                info["notes"].append(f"重排失败，已使用融合排序：{exc}")

        return hits[:top_k], info

    # ---------- 重排 ----------
    def _rerank(self, query: str, hits: list[Hit], mode: str) -> list[Hit]:
        docs = [f"{h.title} {h.heading}\n{h.text}" for h in hits]
        if mode == "api":
            if self.reranker is None:
                raise ModelError("rerank.mode 为 api，但没有配置 rerank.base_url")
            ranked = sorted(self.reranker.rerank(query, docs), key=lambda x: -x[1])
            order = [i for i, _ in ranked if 0 <= i < len(hits)]
        elif mode == "llm":
            if self.llm is None:
                raise ModelError("rerank.mode 为 llm，但没有可用的大模型")
            listing = "\n\n".join(f"[{i + 1}] {d[:400]}" for i, d in enumerate(docs))
            reply = self.llm.chat(
                [
                    {"role": "system", "content":
                        "你是检索结果排序器。根据与问题的相关程度，把资料编号从最相关到最不相关排列。"
                        "只输出编号，用逗号分隔，例如：3,1,2。不要输出任何其他内容。"},
                    {"role": "user", "content": f"问题：{query}\n\n资料：\n{listing}"},
                ],
                temperature=0,
            )
            order = []
            for num in re.findall(r"\d+", reply):
                i = int(num) - 1
                if 0 <= i < len(hits) and i not in order:
                    order.append(i)
        else:
            raise ModelError(f"未知的 rerank.mode：{mode}")
        order += [i for i in range(len(hits)) if i not in order]   # 模型漏掉的补在后面
        return [hits[i] for i in order]
