# -*- coding: utf-8 -*-
"""
用户偏好记忆 —— 生产级设计-agent 的 app/domain/buyer/preference.py

核心设计（面试能讲）：
  1. 分两类：
     - like（正向偏好，如"喜欢小众设计"）
     - dislike（忌口/黑名单，如"不要塑料材质"）
  2. 持久化用 SQLite，跨会话生效（不是短期对话记忆）
  3. 每条偏好带 buyer_id（真实项目会从登录态取，这里简化为 session_id）

为什么要"跨会话"？
  - 短期记忆（对话历史）：刷新页面就没了，存在前端 chatHistory 里
  - 长期记忆（偏好）：用户上次说"我对花生过敏"，下次进来还得记得
    所以要落库
"""

import sqlite3
import os
from datetime import datetime

DB_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "chat.db")


def get_conn():
    return sqlite3.connect(DB_PATH, check_same_thread=False)


def init_preference_db():
    """建偏好表（如果还没建）。"""
    conn = get_conn()
    conn.execute("""
        CREATE TABLE IF NOT EXISTS preferences (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            buyer_id    TEXT NOT NULL,             -- 这里简化为 session_id
            kind        TEXT NOT NULL,             -- 'like' 或 'dislike'
            statement   TEXT NOT NULL,             -- 一句话偏好陈述
            created_at  TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    conn.commit()
    conn.close()


def add_preference(buyer_id: str, kind: str, statement: str) -> dict:
    """
    新增一条偏好。

    :param buyer_id: 用户标识（当前是 session_id）
    :param kind: 'like' 或 'dislike'
    :param statement: 一句话偏好（如"不要塑料材质"）
    :return: 新创建的偏好记录
    """
    conn = get_conn()
    cur = conn.execute(
        "INSERT INTO preferences (buyer_id, kind, statement) VALUES (?, ?, ?)",
        (buyer_id, kind, statement),
    )
    conn.commit()
    pref_id = cur.lastrowid
    conn.close()
    return {
        "id": pref_id,
        "buyer_id": buyer_id,
        "kind": kind,
        "statement": statement,
    }


def list_preferences(buyer_id: str) -> list[dict]:
    """
    拉取某用户的全部偏好（按时间倒序，最新在前）。

    ★ 这里不过滤——调用方（PreferenceSelector）自己决定要注入哪几条
    """
    conn = get_conn()
    cur = conn.execute(
        "SELECT id, kind, statement, created_at FROM preferences "
        "WHERE buyer_id = ? ORDER BY id DESC",
        (buyer_id,),
    )
    rows = cur.fetchall()
    conn.close()
    return [
        {"id": r[0], "kind": r[1], "statement": r[2], "created_at": r[3]}
        for r in rows
    ]


def delete_preference(buyer_id: str, pref_id: int) -> bool:
    """删除一条偏好（用于 forget_preference 工具）。"""
    conn = get_conn()
    cur = conn.execute(
        "DELETE FROM preferences WHERE buyer_id = ? AND id = ?",
        (buyer_id, pref_id),
    )
    conn.commit()
    affected = cur.rowcount
    conn.close()
    return affected > 0


# ============================================================
# ★ 黑名单品牌机制（生产级设计 的"长期记忆：黑名单"）
# ============================================================

def add_blacklisted_brand(buyer_id: str, brand: str) -> dict:
    """把某个品牌加入黑名单（用户不喜欢这个品牌）。

    用法：用户说"我不喜欢 AeroHush 这个牌子" → 调用这个方法
    效果：下次推荐商品时，自动过滤掉 AeroHush 品牌的商品
    """
    return add_preference(buyer_id, "dislike", f"不喜欢 {brand} 品牌")


def list_blacklisted_brands(buyer_id: str) -> list[str]:
    """拉取某用户的全部黑名单品牌（用于推荐时过滤）。

    Returns:
        品牌名列表，如 ["AeroHush", "TrailOx"]
    """
    prefs = list_preferences(buyer_id)
    brands = []
    for p in prefs:
        if p["kind"] == "dislike" and "不喜欢" in p["statement"] and "品牌" in p["statement"]:
            # 从"不喜欢 AeroHush 品牌"里提取"AeroHush"
            brand = p["statement"].replace("不喜欢", "").replace("品牌", "").strip()
            brands.append(brand)
    return brands


def is_blacklisted(buyer_id: str, brand: str) -> bool:
    """检查某品牌是否在用户黑名单里（推荐时过滤用）。"""
    blacklist = list_blacklisted_brands(buyer_id)
    return brand in blacklist
