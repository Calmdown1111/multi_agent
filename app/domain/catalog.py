# -*- coding: utf-8 -*-
"""
商品库 —— 从 JSON 文件加载（生产级设计 的 100 个商品 + SKU 规格机制）

★ 5 种商品类型：
  1. Nomadica 旅行三件套（收纳袋+颈枕+眼罩）
  2. TrailOx 20寸登机行李箱 铝框款
  3. Wanderlite 折叠旅行双肩包 35L
  4. AeroHush 主动降噪蓝牙耳机 Pro
  5. VoltTrek 65W 氮化镓旅行充电器

★ SKU 规格机制：
  每个商品有多个 SKU（不同颜色/价格）
  例：P28383-S1（石墨黑，¥203）、P28383-S2（雾霾蓝，¥220）
"""

import json
from pathlib import Path

# 从 JSON 文件加载商品
_CATALOG_FILE = Path(__file__).parent / "catalog_data.json"

with open(_CATALOG_FILE, "r", encoding="utf-8-sig") as f:
    PRODUCTS = json.load(f)

# ★ 为了兼容旧代码，确保每个商品有 price 字段（取第一个 SKU 的价格）
for p in PRODUCTS:
    if "price" not in p and p.get("skus"):
        p["price"] = p["skus"][0]["price"]
        p["currency"] = p["skus"][0].get("currency", "CNY")

# 建立商品 ID 索引（加速查询）
PRODUCT_BY_ID = {p["id"]: p for p in PRODUCTS}

# 建立 SKU ID 索引（加速 SKU 查询）
SKU_BY_ID = {}
for p in PRODUCTS:
    for sku in p.get("skus", []):
        SKU_BY_ID[sku["sku_id"]] = {**sku, "product_id": p["id"], "product_name": p["name"]}
