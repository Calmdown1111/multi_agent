# -*- coding: utf-8 -*-
"""
会话历史持久化 —— 刷新页面不丢聊天

★ 设计：
  - chat_sessions 表：存会话元数据（session_id、创建时间）
  - chat_messages 表：存消息（role、content、created_at）

★ 流程：
  1. 用户发第一条消息时 → 后端自动创建会话
  2. 每条消息 → 后端自动保存到 SQLite
  3. 刷新页面时 → 前端调 API 加载历史消息
"""

import sqlite3
import json
import time
from pathlib import Path

# ★ SQLite 数据库路径
_DB_PATH = Path(__file__).parent.parent / "data" / "chat.db"


def init_session_db():
    """启动时建表。"""
    _DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(_DB_PATH) as db:
        # 会话表
        db.execute("""
            CREATE TABLE IF NOT EXISTS chat_sessions (
                session_id TEXT PRIMARY KEY,
                buyer_id TEXT NOT NULL,
                created_at REAL NOT NULL,
                last_active REAL NOT NULL
            )
        """)
        # 消息表
        db.execute("""
            CREATE TABLE IF NOT EXISTS chat_messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                cards_json TEXT,
                created_at REAL NOT NULL
            )
        """)
        db.execute("CREATE INDEX IF NOT EXISTS idx_messages_session ON chat_messages(session_id, created_at)")

        # ★ 兼容旧表：如果 cards_json 字段不存在，自动加上
        columns = [row[1] for row in db.execute("PRAGMA table_info(chat_messages)").fetchall()]
        if "cards_json" not in columns:
            print("[session_store] 检测到旧表，自动添加 cards_json 字段...")
            db.execute("ALTER TABLE chat_messages ADD COLUMN cards_json TEXT")


def ensure_session(session_id: str, buyer_id: str = "default-user"):
    """确保会话存在（不存在则创建）。"""
    now = time.time()
    with sqlite3.connect(_DB_PATH) as db:
        db.execute(
            "INSERT OR IGNORE INTO chat_sessions(session_id, buyer_id, created_at, last_active) VALUES(?,?,?,?)",
            (session_id, buyer_id, now, now),
        )
        db.execute(
            "UPDATE chat_sessions SET last_active=? WHERE session_id=?",
            (now, session_id),
        )


def save_message(session_id: str, role: str, content: str, cards_json: str | None = None):
    """保存一条消息到 SQLite（可选存商品卡 JSON）。"""
    ensure_session(session_id)
    now = time.time()
    with sqlite3.connect(_DB_PATH) as db:
        db.execute(
            "INSERT INTO chat_messages(session_id, role, content, cards_json, created_at) VALUES(?,?,?,?,?)",
            (session_id, role, content, cards_json, now),
        )


def load_messages(session_id: str) -> list[dict]:
    """加载某会话的所有消息（含商品卡 JSON）。"""
    with sqlite3.connect(_DB_PATH) as db:
        db.row_factory = sqlite3.Row
        rows = db.execute(
            "SELECT role, content, cards_json, created_at FROM chat_messages WHERE session_id=? ORDER BY created_at ASC",
            (session_id,),
        ).fetchall()
    return [{"role": row["role"], "content": row["content"], "cards_json": row["cards_json"]} for row in rows]


# ★ 启动时建表
init_session_db()
