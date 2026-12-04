"""SQLite 存储：文档、片段（含向量）、问答日志、用户反馈都在一个文件里。

起步阶段用 SQLite + 内存检索足够（几万个片段以内）。数据量再大时，把这里换成
专门的向量数据库即可，检索层（retriever.py）的接口不用变。
"""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path

import numpy as np

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    doc_id   TEXT PRIMARY KEY,
    title    TEXT NOT NULL,
    owner    TEXT,
    updated  TEXT,
    access   TEXT NOT NULL,      -- JSON 数组
    hash     TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS chunks (
    id        INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_id    TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
    seq       INTEGER NOT NULL,
    heading   TEXT,
    text      TEXT NOT NULL,
    tokens    TEXT NOT NULL,     -- 空格分隔的分词结果
    embedding BLOB               -- float32 向量；为空表示还没有向量化
);
CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(doc_id);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS qa_log (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    ts          REAL NOT NULL,
    user_group  TEXT,
    question    TEXT NOT NULL,
    search_query TEXT,
    answer      TEXT,
    refused     INTEGER NOT NULL DEFAULT 0,
    sources     TEXT,            -- JSON
    latency_ms  INTEGER
);
CREATE TABLE IF NOT EXISTS feedback (
    id      INTEGER PRIMARY KEY AUTOINCREMENT,
    ts      REAL NOT NULL,
    log_id  INTEGER NOT NULL REFERENCES qa_log(id),
    rating  INTEGER NOT NULL,    -- 1 有帮助 / -1 没帮助
    comment TEXT
);
"""


class Store:
    def __init__(self, db_path: str | Path):
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._conn.execute("PRAGMA journal_mode = WAL")
        self._lock = threading.Lock()
        with self._lock, self._conn:
            self._conn.executescript(SCHEMA)

    def close(self) -> None:
        self._conn.close()

    # ---------- meta ----------
    def get_meta(self, key: str, default: str | None = None) -> str | None:
        with self._lock:
            row = self._conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return row["value"] if row else default

    def set_meta(self, key: str, value: str) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO meta(key, value) VALUES(?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (key, value),
            )

    def bump_index_version(self) -> None:
        self.set_meta("index_version", str(time.time_ns()))

    # ---------- 文档与片段 ----------
    def doc_hashes(self) -> dict[str, str]:
        with self._lock:
            rows = self._conn.execute("SELECT doc_id, hash FROM documents").fetchall()
        return {r["doc_id"]: r["hash"] for r in rows}

    def docs_missing_embeddings(self) -> set[str]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT DISTINCT doc_id FROM chunks WHERE embedding IS NULL"
            ).fetchall()
        return {r["doc_id"] for r in rows}

    def delete_document(self, doc_id: str) -> None:
        with self._lock, self._conn:
            self._conn.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
            self._conn.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))

    def clear_index(self) -> None:
        with self._lock, self._conn:
            self._conn.execute("DELETE FROM chunks")
            self._conn.execute("DELETE FROM documents")

    def replace_document(self, doc, chunks: list[dict]) -> None:
        """整篇替换：先删旧片段再写新片段，放在一个事务里，不会出现半新半旧。"""
        with self._lock, self._conn:
            self._conn.execute("DELETE FROM chunks WHERE doc_id = ?", (doc.doc_id,))
            self._conn.execute(
                "INSERT INTO documents(doc_id, title, owner, updated, access, hash) "
                "VALUES(?, ?, ?, ?, ?, ?) ON CONFLICT(doc_id) DO UPDATE SET "
                "title = excluded.title, owner = excluded.owner, updated = excluded.updated, "
                "access = excluded.access, hash = excluded.hash",
                (doc.doc_id, doc.title, doc.owner, doc.updated,
                 json.dumps(doc.access, ensure_ascii=False), doc.hash),
            )
            self._conn.executemany(
                "INSERT INTO chunks(doc_id, seq, heading, text, tokens, embedding) "
                "VALUES(?, ?, ?, ?, ?, ?)",
                [
                    (doc.doc_id, i, c["heading"], c["text"], " ".join(c["tokens"]),
                     None if c.get("embedding") is None
                     else np.asarray(c["embedding"], dtype=np.float32).tobytes())
                    for i, c in enumerate(chunks)
                ],
            )

    def all_chunks(self) -> list[sqlite3.Row]:
        with self._lock:
            return self._conn.execute(
                "SELECT c.id, c.doc_id, c.seq, c.heading, c.text, c.tokens, c.embedding, "
                "d.title, d.owner, d.updated, d.access "
                "FROM chunks c JOIN documents d ON d.doc_id = c.doc_id ORDER BY c.doc_id, c.seq"
            ).fetchall()

    def stats(self) -> dict:
        with self._lock:
            docs = self._conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
            chunks = self._conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
            embedded = self._conn.execute(
                "SELECT COUNT(*) FROM chunks WHERE embedding IS NOT NULL").fetchone()[0]
        return {"documents": docs, "chunks": chunks, "embedded": embedded}

    # ---------- 日志与反馈 ----------
    def log_qa(self, *, user_group: str, question: str, search_query: str, answer: str,
               refused: bool, sources: list[dict], latency_ms: int) -> int:
        with self._lock, self._conn:
            cur = self._conn.execute(
                "INSERT INTO qa_log(ts, user_group, question, search_query, answer, refused, "
                "sources, latency_ms) VALUES(?, ?, ?, ?, ?, ?, ?, ?)",
                (time.time(), user_group, question, search_query, answer, int(refused),
                 json.dumps(sources, ensure_ascii=False), latency_ms),
            )
            return int(cur.lastrowid)

    def add_feedback(self, log_id: int, rating: int, comment: str = "") -> bool:
        with self._lock, self._conn:
            exists = self._conn.execute("SELECT 1 FROM qa_log WHERE id = ?", (log_id,)).fetchone()
            if not exists:
                return False
            self._conn.execute(
                "INSERT INTO feedback(ts, log_id, rating, comment) VALUES(?, ?, ?, ?)",
                (time.time(), log_id, rating, comment),
            )
        return True

    def gaps(self, limit: int = 100) -> list[dict]:
        """待补充清单：答不上来的问题 + 被点踩的回答。这是知识库缺口的直接来源。"""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT q.id, q.ts, q.user_group, q.question, q.answer, q.refused,
                       (SELECT f.rating FROM feedback f WHERE f.log_id = q.id
                        ORDER BY f.id DESC LIMIT 1) AS rating,
                       (SELECT f.comment FROM feedback f WHERE f.log_id = q.id
                        ORDER BY f.id DESC LIMIT 1) AS comment
                FROM qa_log q
                WHERE q.refused = 1
                   OR (SELECT f.rating FROM feedback f WHERE f.log_id = q.id
                       ORDER BY f.id DESC LIMIT 1) = -1
                ORDER BY q.id DESC LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]
