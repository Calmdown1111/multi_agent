# -*- coding: utf-8 -*-
"""
BM25 关键词检索 —— 混合检索的另一半

★ 为什么需要 BM25？
  向量检索擅长"语义相关"，但不擅长"精确匹配"：
    - 算"耳机" vs "索尼降噪耳机" = 0.75（能匹配）
    - 但算"P001" vs "索尼降噪耳机" = 0.1（匹配不到）—— 商品 ID 这种精确匹配，向量检索搞不定

  BM25 擅长"关键词精确匹配"：
    - "P001" 命中商品 ID → 直接返回
    - "索尼" 命中 "索尼降噪耳机" → 直接返回

★ 混合检索 = 向量召回（语义相关）+ BM25 召回（关键词精确）
  两路召回的结果合并，取并集 → 再交给 Rerank 重排序（M5c）
"""

from rank_bm25 import BM25Okapi
from app.domain.catalog import PRODUCTS


# ---- 启动时：把所有商品"分词"成 BM25 能吃的格式 ----
# BM25 需要"tokenized corpus"——每个商品是一个词列表
# 中文分词简化版：按字切（不用 jieba，避免依赖）
def _tokenize(text: str) -> list[str]:
    """简单分词：按字切 + 保留英文/数字连续段。"""
    tokens = []
    current = ""
    for ch in text:
        if ch.isalnum():
            current += ch
        else:
            if current:
                tokens.append(current.lower())
                current = ""
            if ch.strip():
                tokens.append(ch)
    if current:
        tokens.append(current.lower())
    return tokens


# 每个商品的"搜索文本" = 商品名 + 品类 + 商品 ID
_product_texts = [f"{p['id']} {p['name']} {p['category']}" for p in PRODUCTS]
_tokenized_corpus = [_tokenize(text) for text in _product_texts]

# ★ 构建 BM25 索引（启动时一次，之后复用）
_bm25 = BM25Okapi(_tokenized_corpus)


def search_products_by_bm25(query: str, top_k: int = 5) -> list[dict]:
    """
    BM25 关键词检索：按关键词精确匹配召回商品。

    对比向量检索：
      向量检索：query="耳机" → 算相似度 → 返回语义相关的商品
      BM25：query="P001" → 关键词精确匹配 → 直接返回 P001

    :param query: 用户搜索词（可能是商品 ID、品牌名、品类名）
    :param top_k: 最多返回 N 个
    :return: 匹配的商品列表
    """
    tokenized_query = _tokenize(query)
    if not tokenized_query:
        return []

    # 算每个商品的 BM25 分数
    scores = _bm25.get_scores(tokenized_query)

    # 按分数从高到低排序，取 top_k
    scored = [(score, product) for score, product in zip(scores, PRODUCTS)]
    scored.sort(key=lambda x: x[0], reverse=True)

    # ★ 过滤掉分数为 0 的（完全没命中）
    filtered = [(s, p) for s, p in scored if s > 0]
    return [p for _, p in filtered[:top_k]]
