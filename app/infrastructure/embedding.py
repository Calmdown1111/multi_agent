# -*- coding: utf-8 -*-
"""
向量召回 / Embedding 模块 —— 生产级设计 的 app/infrastructure/embedding/

LLM 三塔模型 + ANN 检索（复杂）。
我们这里做轻量版：
  - 用百炼的 text-embedding-v4 模型
  - 把文本（商品名/描述/用户提问）转成向量
  - 用余弦相似度算"语义距离"
"""

import os
from dotenv import load_dotenv
from openai import OpenAI

# 先读 .env（原来在 llm.py 里，现在搬这里）
load_dotenv()

# 复用 .env 里的配置
client = OpenAI(
    base_url=os.getenv("LLM_BASE_URL"),
    api_key=os.getenv("LLM_API_KEY"),
)

# 百炼的 embedding 模型（.env 里配的）
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-v4")


def embed_texts(texts: list[str], batch_size: int = 10) -> list[list[float]]:
    """
    把一批文本转成向量（自动分批，百炼单次最多 10 个）。

    :param texts: ["迪卡侬 20L 轻便旅行背包", "索尼 头戴式降噪耳机", ...]
    :param batch_size: 每批大小（百炼限制 10）
    :return:      [[0.12, -0.34, ...], [0.56, 0.78, ...], ...] （每条文本一个向量）
    """
    if not texts:
        return []

    all_embeddings = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        resp = client.embeddings.create(model=EMBEDDING_MODEL, input=batch)
        all_embeddings.extend([item.embedding for item in resp.data])
        print(f"[embedding] 批次 {i // batch_size + 1}/{(len(texts) - 1) // batch_size + 1} 完成（{len(batch)} 个文本）")

    return all_embeddings


def embed_one(text: str) -> list[float]:
    """
    单条文本转向量（用户提问用这个）。
    """
    return embed_texts([text])[0]


# ============================================================
# ★ Ports 适配层（生产级设计 的 ports/adapters）
# ============================================================

from app.domain.ports.retrieval_ports import EmbeddingClient


class DashScopeEmbeddingClient(EmbeddingClient):
    """百炼 text-embedding-v3 的 EmbeddingClient 实现。

    未来要换 OpenAI text-embedding-3-small，只需要新写一个 OpenAIEmbeddingClient 实现类。
    """

    def embed(self, text: str) -> list[float]:
        return embed_one(text)

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        return embed_texts(texts)
