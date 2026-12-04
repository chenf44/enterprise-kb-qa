"""中文分词，供关键词检索（BM25）使用。"""
from __future__ import annotations

import re
import warnings

with warnings.catch_warnings():
    warnings.simplefilter("ignore")  # jieba 在新版 Python 下会打印无害的语法警告
    import jieba

jieba.setLogLevel(60)

# 只去掉对检索没有区分度的虚词和问句套话；宁少勿多，避免误删有用的词
STOPWORDS = frozenset(
    """
    的 了 和 是 在 我 有 吗 呢 吧 啊 呀 也 就 都 而 及 与 或 把 被 让 给 对 向 从 到 要 会 能
    怎么 怎样 如何 什么 为什么 哪里 哪些 哪个 多少 多久 多长 几 请问 可以 需要 应该 一个 这个 那个
    怎么办 时候 自己 一下 还 能够 是否 以及 the a an of to is are how what
    """.split()
)

_HAS_WORD = re.compile(r"[0-9a-zA-Z一-鿿]")


def tokenize(text: str) -> list[str]:
    tokens = []
    for tok in jieba.cut_for_search(text.lower()):
        tok = tok.strip()
        if not tok or tok in STOPWORDS or not _HAS_WORD.search(tok):
            continue
        tokens.append(tok)
    return tokens
