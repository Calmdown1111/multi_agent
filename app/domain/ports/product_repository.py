# -*- coding: utf-8 -*-
"""商品目录端口（ProductRepository）

Domain 不关心商品数据存在哪里（JSON / SQLite / PG），
Infrastructure 提供具体实现（从 JSON 加载 / 从 DB 加载）。
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional


class ProductRepository(ABC):
    """商品仓储接口。

    所有商品查询都通过这个接口，不直接读 JSON 文件。
    """

    @abstractmethod
    def find_by_id(self, product_id: str) -> Optional[dict]:
        """按商品 ID 查单个商品。找不到返回 None。"""
        ...

    @abstractmethod
    def find_by_ids(self, product_ids: list[str]) -> list[dict]:
        """按商品 ID 列表批量查。"""
        ...

    @abstractmethod
    def list_all(self) -> list[dict]:
        """列出全部商品。"""
        ...

    @abstractmethod
    def find_by_brand(self, brand: str) -> list[dict]:
        """按品牌过滤商品。"""
        ...
