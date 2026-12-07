# -*- coding: utf-8 -*-
"""检索基础设施端口（Retrieval Ports）

Domain 不关心用 Qdrant 还是 PG 向量库，不关心 embedding 用 OpenAI 还是百炼。
Infrastructure 提供具体实现。
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass(frozen=True)
class VectorHit:
    """向量召回的一条结果。"""
    product_id: str
    score: float  # 相似度分数（0-1，越高越相关）


class EmbeddingClient(ABC):
    """文本向量化接口。

    今天用百炼 text-embedding-v3，明天可以换 OpenAI text-embedding-3-small。
    """

    @abstractmethod
    def embed(self, text: str) -> list[float]:
        """把单段文本转成向量。"""
        ...

    @abstractmethod
    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """批量转向量。百炼单次最多 10 个文本，实现层要自己分批。"""
        ...


class ProductVectorIndex(ABC):
    """商品向量索引接口。

    今天用 Qdrant 本地模式，明天可以换 Qdrant Server 模式或 PG pgvector。
    """

    @abstractmethod
    def upsert_products(self, products: list[dict], embeddings: list[list[float]]) -> None:
        """把商品 + 向量写入索引。"""
        ...

    @abstractmethod
    def search(self, embedding: list[float], top_k: int, min_score: float = 0.0) -> list[VectorHit]:
        """按向量召回 top_k 个商品，过滤掉分数低于 min_score 的。"""
        ...


class Reranker(ABC):
    """重排序接口。

    今天用百炼 rerank API，明天可以换 Cohere Rerank 或本地 cross-encoder。
    """

    @abstractmethod
    def rerank(self, query: str, products: list[dict], top_k: int) -> list[dict]:
        """把召回的候选商品按相关性重排序，返回 top_k 个。"""
        ...
