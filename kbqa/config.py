"""读取配置：默认值 <- config.yaml <- 环境变量。"""
from __future__ import annotations

import copy
import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent

DEFAULTS: dict = {
    "llm": {
        "base_url": "http://localhost:11434/v1",
        "api_key": "ollama",
        "model": "qwen2.5:7b",
        "temperature": 0.1,
        "timeout": 180,
    },
    "embedding": {
        "base_url": "http://localhost:11434/v1",
        "api_key": "ollama",
        "model": "bge-m3",
        "batch_size": 16,
        "timeout": 180,
    },
    "retrieval": {
        "mode": "hybrid",
        "candidates": 20,
        "top_k": 5,
        "fusion": "score",
        "vector_weight": 0.5,
        "rrf_k": 60,
        "min_vector_score": 0.3,
    },
    "rerank": {"mode": "none", "base_url": "", "api_key": "", "model": "", "candidates": 10},
    "chunking": {"max_chars": 800, "overlap": 100},
    "paths": {"docs": "data/docs", "db": "data/kb.sqlite"},
    "default_access": ["all"],
    "groups": {"employee": "普通员工", "it": "IT 运维"},
    "query_rewrite": True,
    "history_turns": 3,
    "server": {"host": "127.0.0.1", "port": 8000},
}


def _merge(base: dict, extra: dict) -> dict:
    for key, value in extra.items():
        # groups 整体替换，避免用户删掉的组又被默认值补回来
        if isinstance(value, dict) and isinstance(base.get(key), dict) and key != "groups":
            _merge(base[key], value)
        else:
            base[key] = value
    return base


def load_config(path: str | os.PathLike | None = None) -> dict:
    cfg_path = Path(path or os.environ.get("KBQA_CONFIG") or ROOT / "config.yaml")
    cfg = copy.deepcopy(DEFAULTS)
    base_dir = ROOT
    if cfg_path.exists():
        _merge(cfg, yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {})
        base_dir = cfg_path.resolve().parent

    for section in ("llm", "embedding", "rerank"):
        for key in ("base_url", "api_key", "model"):
            value = os.environ.get(f"KBQA_{section.upper()}_{key.upper()}")
            if value:
                cfg[section][key] = value

    threshold = os.environ.get("KBQA_MIN_VECTOR_SCORE")
    if threshold:
        cfg["retrieval"]["min_vector_score"] = float(threshold)

    for key in ("docs", "db"):
        override = os.environ.get(f"KBQA_{key.upper()}_PATH")
        p = Path(override or cfg["paths"][key])
        if not p.is_absolute():
            p = base_dir / p
        cfg["paths"][key] = str(p)

    for section in ("llm", "embedding", "rerank"):
        cfg[section]["base_url"] = (cfg[section].get("base_url") or "").rstrip("/")
    return cfg
