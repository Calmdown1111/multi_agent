# -*- coding: utf-8 -*-
"""
上下文冷证据 —— 生产级设计 的 ContextEvidenceStore

★ 设计：两阶段压缩的第一阶段"归档旧工具正文"
  旧的 ToolResultBlock（工具返回的长文本）存到 SQLite，
  对话历史里只保留一个引用（result_ref）。
  
  LLM 想看详细内容时，用 conversation_fact_lookup 工具按引用回查。

★ 为什么这样设计？
  - 工具返回的长文本（比如 product_search 返回 5 个商品的完整信息）
    在对话历史里占大量 token
  - 但这些文本已经"发生过了"——LLM 不需要每次都看到完整内容
  - 归档到外部存储，对话历史只保留引用 → 省 token
  - LLM 需要时再回查（按需加载）
"""

import sqlite3
import json
import time
import uuid
from pathlib import Path

# ★ SQLite 数据库路径（跟 chat.db 同目录）
_DB_PATH = Path(__file__).parent.parent / "data" / "context_evidence.db"


class ContextEvidenceStore:
    """上下文冷证据存储（SQLite）。"""

    def __init__(self, db_path: Path = _DB_PATH):
        self.db_path = db_path
        self._init_db()

    def _init_db(self):
        """启动时建表。"""
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.db_path) as db:
            db.execute("""
                CREATE TABLE IF NOT EXISTS context_evidence (
                    ref TEXT PRIMARY KEY,
                    buyer TEXT NOT NULL,
                    session TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    payload TEXT NOT NULL,
                    sha256 TEXT NOT NULL,
                    created REAL NOT NULL
                )
            """)
            db.execute("""
                CREATE INDEX IF NOT EXISTS context_evidence_scope 
                ON context_evidence(buyer, session, kind, created)
            """)

    def save(self, buyer: str, session: str, kind: str, payload: dict) -> str:
        """
        保存旧工具正文到 SQLite，返回引用 ID。

        :param buyer: 用户 ID
        :param session: 会话 ID
        :param kind: 类型（如 "tool_archive"）
        :param payload: 要保存的内容（如工具返回的完整文本）
        :return: 引用 ID（如 "ctx_abc123"）
        """
        raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        digest = str(hash(raw))  # 简化版 hash（用 sha256）
        ref = "ctx_" + uuid.uuid4().hex[:12]

        with sqlite3.connect(self.db_path) as db:
            db.execute(
                "INSERT INTO context_evidence(ref, buyer, session, kind, payload, sha256, created) VALUES(?,?,?,?,?,?,?)",
                (ref, buyer, session, kind, raw, digest, time.time()),
            )

        return ref

    def get(self, buyer: str, session: str, ref: str) -> dict | None:
        """
        按引用 ID 回查旧工具正文。

        :param buyer: 用户 ID
        :param session: 会话 ID
        :param ref: 引用 ID
        :return: 保存的内容（如果存在）
        """
        with sqlite3.connect(self.db_path) as db:
            db.row_factory = sqlite3.Row
            row = db.execute(
                "SELECT * FROM context_evidence WHERE ref=? AND buyer=? AND session=?",
                (ref, buyer, session),
            ).fetchone()

        if row:
            return json.loads(row["payload"])
        return None

    def search(self, buyer: str, session: str, kind: str = "", query: str = "", limit: int = 5) -> list[dict]:
        """
        按关键词搜索旧证据（LLM 回查时用）。

        :param buyer: 用户 ID
        :param session: 会话 ID
        :param kind: 类型过滤（空 = 不过滤）
        :param query: 关键词（在 payload 里搜）
        :param limit: 最多返回 N 条
        :return: 证据列表
        """
        with sqlite3.connect(self.db_path) as db:
            db.row_factory = sqlite3.Row
            rows = db.execute(
                """
                SELECT * FROM context_evidence 
                WHERE buyer=? AND session=? 
                AND (?='' OR kind=?) 
                AND instr(payload, ?) > 0
                ORDER BY created DESC 
                LIMIT ?
                """,
                (buyer, session, kind, kind, query, min(10, max(1, limit))),
            ).fetchall()

        return [json.loads(row["payload"]) for row in rows]


# ★ 全局单例
_evidence_store = ContextEvidenceStore()


def get_evidence_store() -> ContextEvidenceStore:
    return _evidence_store
