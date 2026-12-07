# -*- coding: utf-8 -*-
"""
偏好硬过滤器 —— 生产级设计 的 preference_alias_filter.py

★ 核心设计哲学（面试重点）：
  dislike（忌口/黑名单）是"安全底线"——不能靠 LLM 自觉，
  必须在代码层硬过滤，让 LLM 根本看不到违规商品。

例子：
  用户说"不要塑料材质"
    → 后端提取关键词"塑料"
    → 查别名表：["塑料", "塑胶", "plastic", "PVC"]
    → product_search 时，把 name/category 命中这些词的商品直接剔除
    → LLM 看到的搜索结果已经是"无塑料"商品了

为什么这是生产级？
  LLM 是概率模型，可能"忘记"用户偏好（尤其长对话后）。
  但代码硬过滤是确定性的——100% 不会违规。
"""

import re
from app.domain.preferences import list_preferences

# ★ 别名映射表：关键词 → 该关键词的所有变体
# 真实项目里这表会很大（材质/成分/品牌等），这里只演示几个常见的
_ALIAS_MAP = {
    "塑料": ["塑料", "塑胶", "plastic", "PVC", "树脂"],
    "花生": ["花生", "peanut", "花生仁", "花生油"],
    "辣": ["辣", "spicy", "麻辣", "香辣"],
    "麸质": ["麸质", "gluten", "小麦粉", "面筋"],
    "贵": ["贵"],   # 没有别名，只是占位
}


def _extract_keywords(statement: str) -> list[str]:
    """
    从偏好语句里提取关键词。

    简化实现：遍历别名表，看语句里包含哪个关键词。
    （真实项目会用 LLM 提取，更智能）
    """
    keywords = []
    for keyword, aliases in _ALIAS_MAP.items():
        for alias in aliases:
            if alias.lower() in statement.lower():
                keywords.append(keyword)
                break
    return keywords


def get_dislike_keywords(buyer_id: str) -> list[str]:
    """
    拿到当前用户所有 dislike 偏好的关键词列表。

    例如：用户有两条 dislike
      - "对花生过敏" → 提取 "花生"
      - "不要塑料材质" → 提取 "塑料"
    返回：["花生", "塑料"]
    """
    prefs = list_preferences(buyer_id)
    keywords = []
    for p in prefs:
        if p["kind"] == "dislike":
            keywords.extend(_extract_keywords(p["statement"]))
    # 去重
    return list(set(keywords))


def filter_products_by_dislike(products: list[dict], buyer_id: str) -> tuple[list[dict], list[str]]:
    """
    ★ 硬过滤：把命中 dislike 关键词的商品剔除。

    :param products: 原始商品列表
    :param buyer_id: 用户 id
    :return: (过滤后的商品列表, 被剔除的关键词列表)
    """
    keywords = get_dislike_keywords(buyer_id)
    if not keywords:
        return products, []

    # 把所有关键词的别名都展开（比如 "塑料" → ["塑料", "塑胶", "plastic"]）
    banned_words = []
    for kw in keywords:
        banned_words.extend(_ALIAS_MAP.get(kw, [kw]))

    # 过滤：商品名/分类命中任何 banned_word 的都剔除
    kept = []
    for p in products:
        haystack = f"{p.get('name', '')} {p.get('category', '')}".lower()
        if any(bw.lower() in haystack for bw in banned_words):
            continue  # 命中黑名单，剔除
        kept.append(p)

    return kept, keywords
