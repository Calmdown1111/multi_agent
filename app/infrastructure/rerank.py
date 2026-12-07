# -*- coding: utf-8 -*-
"""
Rerank 重排序 —— 用阿里百炼的专门 rerank API（生产级设计 的 HttpReranker）

★ 为什么不用 LLM rerank？
  - LLM 输出不稳定（有时候 JSON，有时候文本解释）
  - JSON 解析经常失败

★ 解决方案（生产级设计）：
  - 用阿里百炼的专门 rerank 模型（gte-rerank-v2）
  - 这是 cross-encoder 模型（不是 LLM），输出稳定
  - 直接返回分数列表 [0.9, 0.7, 0.5]

★ 参考：
  - 
  - 阿里百炼 rerank API: https://help.aliyun.com/zh/model-studio/text-rerank-api
"""

import os
import httpx
from dotenv import load_dotenv

load_dotenv()

# 百炼 rerank API（DashScope 原生接口，不是 OpenAI 兼容接口）
_RERANK_URL = "https://dashscope.aliyuncs.com/api/v1/services/rerank/text-rerank/text-rerank"
_API_KEY = os.getenv("LLM_API_KEY")
_MODEL = "gte-rerank-v2"


def rerank_products(user_query: str, candidates: list[dict], top_k: int = 3) -> list[dict]:
    """
    Rerank：用百炼 rerank API 对候选商品重新打分排序。

    :param user_query: 用户原始需求（如"找个 200 元以内的背包"）
    :param candidates: 第一阶段召回的候选商品列表
    :param top_k: 最终返回 top N 个
    :return: 按相关性排序后的商品列表
    """
    if not candidates:
        return []

    # ① 准备文档列表（商品名 + 描述）
    documents = [
        f"{p['name']}（{p['category']}，¥{p['price']}）"
        for p in candidates
    ]

    try:
        # ② 调用百炼 rerank API
        response = httpx.post(
            _RERANK_URL,
            headers={
                "Authorization": f"Bearer {_API_KEY}",
                "Content-Type": "application/json",
            },
            json={
                "model": _MODEL,
                "input": {
                    "query": user_query,
                    "documents": documents,
                },
                "parameters": {
                    "top_n": top_k,
                },
            },
            timeout=10.0,
        )
        response.raise_for_status()
        result = response.json()

        # ③ 解析返回结果
        # 百炼返回格式：{"output": {"results": [{"index": 0, "relevance_score": 0.9}, ...]}}
        results = result.get("output", {}).get("results", [])

        print(f"[rerank] 百炼 rerank 成功，候选 {len(candidates)} 个 → 取 top {top_k} 个")

        # ④ 按分数排序
        scored_products = []
        for r in results:
            idx = r["index"]
            score = r["relevance_score"]
            product = candidates[idx].copy()
            product["rerank_score"] = score
            scored_products.append(product)

        # 已经按分数排序了（百炼返回就是排序好的）
        for p in scored_products[:top_k]:
            print(f"  {p['id']}: {p['name']} (rerank_score={p.get('rerank_score', 0):.3f})")

        return scored_products[:top_k]

    except Exception as e:
        print(f"[rerank] 百炼 rerank 失败，fallback 到向量分数排序: {e}")
        # fallback：用向量分数排序
        ranked = sorted(candidates, key=lambda p: p.get("score", 0), reverse=True)
        for p in ranked[:top_k]:
            print(f"  {p['id']}: {p['name']} (score={p.get('score', 0):.3f}) [fallback]")
        return ranked[:top_k]


# ============================================================
# ★ Ports 适配层（生产级设计 的 ports/adapters）
# ============================================================

from app.domain.ports.retrieval_ports import Reranker


class DashScopeReranker(Reranker):
    """百炼 rerank API 的 Reranker 实现。

    未来要换 Cohere Rerank 或本地 cross-encoder，只需要新写一个实现类。
    """

    def rerank(self, query: str, products: list[dict], top_k: int) -> list[dict]:
        return rerank_products(query, products, top_k=top_k)
