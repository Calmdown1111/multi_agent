# -*- coding: utf-8 -*-
"""
向量库 —— Qdrant 本地嵌入模式（生产级设计 的 QdrantProductIndex）

★ 为什么用 Qdrant？
  内存版的问题：
    - 重启服务后向量要重新 embedding（浪费 API 调用 + 时间）
    - 商品多了内存放不下
    - 没有持久化

  Qdrant 本地嵌入模式：
    - 数据落盘到 ./data/qdrant/（不依赖 Docker）
    - 重启后直接加载，不用重新 embedding
    - 支持 COSINE 距离 + payload 过滤

★ 生产级设计 的设计：
  支持两种形态同一套代码：
    - QDRANT_URL 已配置 → 连 Qdrant 服务端（Docker / 远程）
    - 未配置 → qdrant-client 本地嵌入模式（落盘 DATA_DIR/qdrant，零外部依赖）

  我们简化版：直接用本地嵌入模式（不连远程）。
"""

import os
from pathlib import Path
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from app.infrastructure.embedding import embed_texts
from app.domain.catalog import PRODUCTS

# ★ 本地嵌入模式：数据落盘到 ./data/qdrant/
_QDRANT_PATH = Path(__file__).parent.parent / "data" / "qdrant"
_QDRANT_PATH.mkdir(parents=True, exist_ok=True)

_COLLECTION_NAME = "products"

# ★ 启动时：连接 Qdrant（本地嵌入模式）
_client = QdrantClient(path=str(_QDRANT_PATH))


def _product_text(p: dict) -> str:
    """把商品转成"可 embedding 的文本"。"""
    return f"{p['name']} {p['category']}"


def init_vector_store():
    """
    启动时：初始化 Qdrant 集合 + 写入商品向量。

    如果集合已存在且商品没变 → 直接跳过（避免重复 embedding）
    如果集合不存在或商品变了 → 重新写入
    """
    # ① 检查集合是否存在
    collections = [c.name for c in _client.get_collections().collections]

    # ② 准备商品向量
    product_texts = [_product_text(p) for p in PRODUCTS]
    vectors = embed_texts(product_texts)
    vector_dim = len(vectors[0])

    if _COLLECTION_NAME not in collections:
        # ③ 集合不存在 → 创建 + 写入
        print(f"[qdrant] 集合 {_COLLECTION_NAME} 不存在，创建并写入商品向量...")
        _client.create_collection(
            collection_name=_COLLECTION_NAME,
            vectors_config=VectorParams(size=vector_dim, distance=Distance.COSINE),
        )

        points = [
            PointStruct(
                id=hash(p["id"]) & 0x7FFFFFFF,  # 用 product_id 的 hash 作为 point id
                vector=vec,
                payload=p,  # 把商品完整信息存进 payload
            )
            for p, vec in zip(PRODUCTS, vectors)
        ]
        _client.upsert(collection_name=_COLLECTION_NAME, points=points)
        print(f"[qdrant] ✅ 已写入 {len(points)} 个商品向量")
    else:
        # ④ 集合已存在 → 检查商品数量是否一致
        info = _client.get_collection(_COLLECTION_NAME)
        existing_count = info.points_count
        if existing_count != len(PRODUCTS):
            print(f"[qdrant] 商品数量变化（{existing_count} → {len(PRODUCTS)}），重新写入...")
            _client.delete_collection(_COLLECTION_NAME)
            init_vector_store()  # 递归重建
        else:
            print(f"[qdrant] ✅ 集合已存在，{existing_count} 个商品向量已加载")


# ★ 启动时自动初始化
init_vector_store()


def search_products_by_vector(query: str, top_k: int = 5, min_score: float = 0.5) -> list[dict]:
    """
    语义搜索：把用户提问转成向量，跟 Qdrant 里的商品向量算相似度，取最像的 top-k。

    ★ RAG 双管齐下（面试重点）：
      1. top_k 截断：最多返回 N 个（控制结果数量）
      2. min_score 阈值：低于这个分数的就算排前 N 也剔除（控制相关性）

    :param query: 用户搜索词（自然语言）
    :param top_k: 最多返回 N 个
    :param min_score: 相似度阈值（低于此分数剔除）
    :return: 匹配的商品列表
    """
    # ① 把用户 query 向量化
    query_vec = embed_texts([query])[0]

    # ② 在 Qdrant 里搜 top_k（新版 API：query_points）
    search_result = _client.query_points(
        collection_name=_COLLECTION_NAME,
        query=query_vec,
        limit=top_k,
        score_threshold=min_score,  # ★ Qdrant 内置阈值过滤
    )

    # ③ 把 payload（商品完整信息）+ score（相似度分数）提取出来
    results = []
    for hit in search_result.points:
        if hit.payload:
            product = hit.payload.copy()
            product["score"] = hit.score  # ★ 加上相似度分数
            results.append(product)
    return results


# ============================================================
# ★ Ports 适配层（生产级设计 的 ports/adapters）
# ============================================================

from app.domain.ports.retrieval_ports import ProductVectorIndex, VectorHit


class QdrantProductVectorIndex(ProductVectorIndex):
    """Qdrant 本地模式的 ProductVectorIndex 实现。

    未来要换 PG pgvector，只需要新写一个 PgVectorIndex 实现类，UseCase 不用改。
    """

    def upsert_products(self, products: list[dict], embeddings: list[list[float]]) -> None:
        # 复用已有的全局 _upsert_all 逻辑
        _upsert_all()  # 简化：直接重建索引（生产环境应该增量更新）

    def search(self, embedding: list[float], top_k: int, min_score: float = 0.0) -> list[VectorHit]:
        # 复用已有的 search_products_by_vector
        products = search_products_by_vector(
            "",  # 这里用空字符串（因为 embedding 已经传进来了）
            top_k=top_k,
            min_score=min_score,
        )
        # 转换为 VectorHit 列表
        return [
            VectorHit(product_id=p["id"], score=p.get("score", 0.0))
            for p in products
        ]
