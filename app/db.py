# -*- coding: utf-8 -*-
"""
SQLite 持久化 —— Step 8

生产级设计-agent 的 app/infrastructure/persistence/sql/

之前对话存在内存字典 MEMORY 里，重启就没了。
现在改成存进 SQLite：
  - 一张表 messages，按 session_id 存每一条对话
  - 服务器重启后，从数据库把历史读出来继续聊

用 Python 自带的 sqlite3，不需要装任何东西。
"""

import sqlite3
import json
import os

# 数据库文件放在项目根目录（真实项目会用 DATA_DIR 管理）
DB_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "chat.db")


def get_conn():
    """拿到一个数据库连接。check_same_thread=False 是 FastAPI 多线程要求的。"""
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    return conn


def init_db():
    """建表（如果还没建）。服务器启动时调用一次。"""
    conn = get_conn()
    conn.execute("""
        CREATE TABLE IF NOT EXISTS messages (
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            role       TEXT NOT NULL,          -- system / user / assistant / tool
            content    TEXT NOT NULL,          -- 消息内容
            tool_call_id TEXT,                 -- 工具消息才需要
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    conn.commit()
    conn.close()


def load_history(session_id: str) -> list:
    """从数据库读出某个会话的全部历史消息（按时间顺序）。"""
    conn = get_conn()
    cur = conn.execute(
        "SELECT role, content, tool_call_id FROM messages WHERE session_id = ? ORDER BY id",
        (session_id,),
    )
    history = []
    for role, content, tool_call_id in cur.fetchall():
        msg = {"role": role, "content": content}
        # 工具消息要带上 tool_call_id（OpenAI 接口要求）
        if tool_call_id:
            msg["tool_call_id"] = tool_call_id
        history.append(msg)
    conn.close()
    return history


def save_message(session_id: str, role: str, content: str, tool_call_id: str = None):
    """把一条消息存进数据库。"""
    conn = get_conn()
    conn.execute(
        "INSERT INTO messages (session_id, role, content, tool_call_id) VALUES (?, ?, ?, ?)",
        (session_id, role, content, tool_call_id),
    )
    conn.commit()
    conn.close()
