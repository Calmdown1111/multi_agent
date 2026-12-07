# -*- coding: utf-8 -*-
"""JsonProductRepository（从 JSON 文件加载商品的 ProductRepository 实现）

★ 这是 Infrastructure 层的"适配器"：
  - Domain 定义接口（ProductRepository）
  - 这里实现接口（从 JSON 加载）
  - 未来要换 SQLite/PG，只需要新写一个实现类，UseCase 不用改
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from app.domain.ports.product_repository import ProductRepository


class JsonProductRepository(ProductRepository):
    """从 catalog_data.json 加载商品的仓储实现。"""

    def __init__(self, catalog_file: Optional[Path] = None):
        if catalog_file is None:
            # 默认加载同目录下的 catalog_data.json
            catalog_file = Path(__file__).parent.parent / "domain" / "catalog_data.json"

        with open(catalog_file, "r", encoding="utf-8-sig") as f:
            self._products = json.load(f)

        # 为了兼容旧代码，确保每个商品有 price 字段（取第一个 SKU 的价格）
        for p in self._products:
            if "price" not in p and p.get("skus"):
                p["price"] = p["skus"][0]["price"]
                p["currency"] = p["skus"][0].get("currency", "CNY")

        # 建立商品 ID 索引
        self._by_id = {p["id"]: p for p in self._products}

    def find_by_id(self, product_id: str) -> Optional[dict]:
        return self._by_id.get(product_id)

    def find_by_ids(self, product_ids: list[str]) -> list[dict]:
        return [self._by_id[pid] for pid in product_ids if pid in self._by_id]

    def list_all(self) -> list[dict]:
        return self._products

    def find_by_brand(self, brand: str) -> list[dict]:
        return [p for p in self._products if p.get("brand") == brand]


# ★ 全局单例（兼容旧代码）
# 旧代码直接 from app.domain.catalog import PRODUCT_BY_ID
# 新代码用 product_repository.find_by_id(pid)
product_repository = JsonProductRepository()
