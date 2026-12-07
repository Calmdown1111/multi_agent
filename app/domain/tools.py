# -*- coding: utf-8 -*-
"""
工具集 —— Step 4（已用 pydantic 重构）

重构后：
  - 每个工具的参数，用一个 pydantic 模型定义（ProductSearchParams / CreateOrderParams）
  - 参数的"业务描述"写在 Field(description=...) 里
  - 这些模型会被自动转成 JSON Schema（不用再手写那段长 JSON）

记住这个核心观念：
    【工具 = 一个普通的 Python 函数】
    大模型不会自己查数据库，它只会"决定要不要调用这个函数、传什么参数"。
"""

from pydantic import BaseModel, Field

# ★ 新增：从向量库导入语义搜索
from app.infrastructure.vector_store import search_products_by_vector
from app.domain.catalog import PRODUCTS
from app.domain.preferences import (
    add_preference,
    list_preferences,
    delete_preference,
)
from app.domain.preference_filter import filter_products_by_dislike
from app.infrastructure.query_rewrite import rewrite_query
from app.infrastructure.bm25_store import search_products_by_bm25
from app.infrastructure.rerank import rerank_products

# ★ 当前用户（真实项目从登录态取；这里简化为全局变量，由 server.py 在请求时设置）
_CURRENT_BUYER_ID = "default-user"


def set_current_buyer(buyer_id: str):
    """server.py 在每次请求时调用，告诉工具"当前是谁在说话"。"""
    global _CURRENT_BUYER_ID
    _CURRENT_BUYER_ID = buyer_id


def get_current_buyer() -> str:
    return _CURRENT_BUYER_ID


# ---- 工具的参数模型（pydantic 会自动生成对应的 JSON Schema）----
class ProductSearchParams(BaseModel):
    keyword: str = Field(default="", description="商品关键词，比如'背包'、'耳机'")
    price_max: float | None = Field(default=None, description="价格上限（元），不限价则不传")


class CreateOrderParams(BaseModel):
    product_id: str = Field(description="商品 id，比如 'P001'、'P003'")
    quantity: int = Field(default=1, description="买几件，默认 1 件")


# ★ 新增：查订单 / 取消订单 的参数模型
class ListOrdersParams(BaseModel):
    # 没有必填参数——查订单就是"列出全部"，所以给个默认空字段
    only_active: bool = Field(default=False, description="是否只看未完成的（非已取消）订单")


class CancelOrderParams(BaseModel):
    order_id: str = Field(description="要取消的订单号，比如 'O0001'")


# ---- 商品库（已移到 catalog.py，避免循环导入）----
# PRODUCTS 从 catalog.py 导入


def product_search(
    keyword: str = "",
    price_max: float | None = None,
) -> list[dict]:
    """
    搜索商品工具（升级版：查询改写 + 混合检索）。

    ★ RAG 四阶段（面试重点）：
      1. 查询改写（Query Understanding）：
         把用户口语化需求（"我想去徒步"）改写成"适合向量检索的关键词"（"户外背包"）
      2. 混合召回（Hybrid Recall）：
         - 向量召回（语义相关）：query="背包" → 算相似度 → 返回 top 5
         - BM25 召回（关键词精确）：query="P001" → 精确匹配 → 返回 top 5
         - 两路结果合并取并集
      3. 硬过滤（Filter）：
         价格过滤 + dislike 偏好硬过滤
      4. （M5c 将加 Rerank 重排序）

    为什么需要混合检索？
      向量检索擅长"语义相关"，但不擅长"精确匹配"：
        - 算"P001" vs "索尼降噪耳机" = 0.1（匹配不到）
      BM25 擅长"关键词精确匹配"：
        - "P001" 命中商品 ID → 直接返回
      两路合并，既覆盖语义相关，又覆盖精确匹配。

    :param keyword:  用户搜索词（自然语言，不一定包含商品名）
    :param price_max: 价格上限（元）；None 表示不限价
    :return: 匹配的商品列表
    """
    # ① ★ 查询改写：把用户口语化需求改写成"适合向量检索的关键词"
    rewritten_keyword = rewrite_query(keyword)
    print(f"[product_search] 原始 query: {keyword} → 改写后: {rewritten_keyword}")

    # ② ★ 混合召回：向量召回（语义相关）+ BM25 召回（关键词精确）
    vector_candidates = search_products_by_vector(rewritten_keyword, top_k=5)
    bm25_candidates = search_products_by_bm25(keyword, top_k=5)  # BM25 用原始 query（关键词精确匹配）

    # 合并取并集（按 id 去重）
    seen_ids = set()
    candidates = []
    for p in vector_candidates + bm25_candidates:
        if p["id"] not in seen_ids:
            seen_ids.add(p["id"])
            candidates.append(p)

    print(f"[product_search] 向量召回 {len(vector_candidates)} 个 + BM25 召回 {len(bm25_candidates)} 个 → 合并 {len(candidates)} 个")

    # ③ ★ Rerank 重排序（两阶段检索的第二阶段）
    #    第一阶段（Recall）：快速召回 top 5 候选（向量 + BM25）
    #    第二阶段（Rank）：用 LLM 对这 5 个候选重新打分，取 top 3
    #    这样排序更精准——向量分数和 BM25 分数量纲不同，不能直接比
    candidates = rerank_products(keyword, candidates, top_k=3)

    # ④ 再用价格上限过滤（向量搜索管"语义相关"，价格过滤管"硬条件"）
    if price_max is not None:
        candidates = [p for p in candidates if p["price"] <= price_max]

    # ③ ★ 硬过滤：把命中用户 dislike 偏好的商品剔除（M4 子特性 A）
    #    这一步在代码层做，不依赖 LLM 自觉——安全底线
    buyer_id = get_current_buyer()
    candidates, banned = filter_products_by_dislike(candidates, buyer_id)
    if banned:
        # 把"已剔除哪些"打到结果里，让 LLM 知道为什么结果变少了
        # （LLM 看到 candidates 数量变少，会主动跟用户解释"已按你的偏好过滤"）
        pass  # 实际不修改返回，但可以在这里加日志

    return candidates


# ---- 订单库（真实项目里这是数据库表）----
ORDERS: list[dict] = []
_order_seq = 0  # 简单的自增订单号


def create_order(product_id: str, quantity: int = 1) -> dict:
    """
    下单工具（第二个工具，写操作）。

    对比 product_search（只读：搜出来给你看），
    create_order 是"写"：真的往订单库里记一条。

    :param product_id: 商品 id，比如 "P001"（注意：现在传的是 id 不是名字）
    :param quantity:   买几件
    :return: 下单成功的订单信息
    """
    global _order_seq

    # 先在商品库里找到这个 id 对应的商品
    product = next((p for p in PRODUCTS if p["id"] == product_id), None)
    if product is None:
        # 商品不存在，返回一个错误结果（大模型会看到，然后换 id 重试）
        return {"ok": False, "error": f"商品 {product_id} 不存在，请先用 product_search 查正确的 id"}

    _order_seq += 1
    order = {
        "order_id": f"O{_order_seq:04d}",       # 订单号 O0001
        "product_id": product_id,
        "product_name": product["name"],
        "quantity": quantity,
        "total_price": product["price"] * quantity,  # 总价
        "status": "已下单",
    }
    ORDERS.append(order)
    return order


def list_orders(only_active: bool = False) -> list[dict]:
    """
    查订单工具。

    :param only_active: True 时只返回"已下单"状态的，排除已取消的
    :return: 订单列表
    """
    if only_active:
        return [o for o in ORDERS if o["status"] == "已下单"]
    return list(ORDERS)


def cancel_order(order_id: str) -> dict:
    """
    取消订单工具（写操作的逆向）。

    :param order_id: 订单号，比如 O0001
    :return: 取消结果
    """
    for order in ORDERS:
        if order["order_id"] == order_id:
            if order["status"] == "已取消":
                return {"ok": False, "error": f"订单 {order_id} 已经是已取消状态"}
            order["status"] = "已取消"
            return {"ok": True, "order_id": order_id, "status": "已取消"}
    return {"ok": False, "error": f"找不到订单 {order_id}"}


# ============================================================
# ★ 偏好记忆工具（生产级设计 的 remember_preference_tool）
# ============================================================

def remember_preference(kind: str, statement: str) -> dict:
    """
    记住买家的一条长期偏好（跨会话生效）。

    ★ 调用时机（重要）：
      - 当用户表达"稳定偏好"时调用（如"我对花生过敏"、"我从来不买塑料"）
      - 一次性的临时要求（如"这次要红色"）不要记

    :param kind: 'like'（正向偏好，如"喜欢小众设计"）或 'dislike'（忌口/黑名单，如"不要塑料材质"）
    :param statement: 一句话偏好陈述，10 字以内最佳，如"不要塑料材质"
    :return: 保存结果
    """
    if kind not in ("like", "dislike"):
        return {"ok": False, "error": f"kind 必须是 'like' 或 'dislike'，收到 {kind!r}"}

    buyer_id = get_current_buyer()
    pref = add_preference(buyer_id=buyer_id, kind=kind, statement=statement)
    return {
        "ok": True,
        "message": f"已记住偏好：[{kind}] {statement}",
        "preference_id": pref["id"],
    }


def list_user_preferences() -> list[dict]:
    """
    查询当前买家的全部偏好（用于回答"我之前都告诉过你什么？"这类问题）。

    :return: 偏好列表（最新在前）
    """
    buyer_id = get_current_buyer()
    prefs = list_preferences(buyer_id)
    if not prefs:
        return [{"message": "当前用户还没有任何偏好记录"}]
    return prefs


def forget_preference(preference_id: int) -> dict:
    """
    忘记一条偏好（用户说"上次那个偏好不算数了"）。

    :param preference_id: 要删除的偏好 id（从 list_user_preferences 拿到）
    :return: 删除结果
    """
    buyer_id = get_current_buyer()
    ok = delete_preference(buyer_id, preference_id)
    if ok:
        return {"ok": True, "message": f"已忘记偏好 #{preference_id}"}
    return {"ok": False, "error": f"找不到偏好 #{preference_id}（可能不是你的）"}


# ============================================================
# ★ 新增：conversation_fact_lookup（生产级设计 的同名工具）
# ============================================================
from app.infrastructure.context_evidence import get_evidence_store


def conversation_fact_lookup(query: str) -> list[dict]:
    """
    回查旧对话历史中归档的工具正文。

    ★ 为什么需要这个工具？
      两阶段压缩时，旧的工具返回长文本会被归档到 SQLite，
      对话历史里只保留引用（result_ref）。
      LLM 想看详细内容时，用这个工具按关键词回查。

    :param query: 关键词（在归档的正文里搜）
    :return: 匹配的证据列表
    """
    buyer_id = get_current_buyer()
    store = get_evidence_store()
    results = store.search(
        buyer=buyer_id,
        session="default",  # 简化版：会话 ID 固定
        kind="tool_archive",
        query=query,
        limit=5,
    )
    if not results:
        return [{"message": f"没有找到包含 '{query}' 的旧证据"}]
    return results


# ============================================================
# ★ SKU 规格查询工具（生产级设计 的"找出全部黑色 SKU"场景）
# ============================================================
from app.domain.catalog import SKU_BY_ID


class SearchSkuBySpecParams(BaseModel):
    spec_keyword: str = Field(
        description="规格关键词，比如'黑'、'蓝'、'白'（会模糊匹配，比如'黑'能匹配'石墨黑'、'曜石黑'）"
    )


def search_skus_by_spec(spec_keyword: str) -> list[dict]:
    """
    按 SKU 规格关键词查询（比如"找出全部黑色 SKU"）。

    ★ 生产级设计 的评测场景：
      - "找出全部黑色规格（包括石墨黑、曜石黑等黑色命名）"
      - 用户说"黑色"，要能匹配"石墨黑"、"曜石黑"、"爵士黑"等变体

    :param spec_keyword: 规格关键词（模糊匹配）
    :return: 匹配的 SKU 列表
    """
    keyword = spec_keyword.strip().lower()
    if not keyword:
        return [{"message": "规格关键词不能为空"}]

    results = []
    for sku_id, sku in SKU_BY_ID.items():
        spec = sku.get("spec", "").lower()
        if keyword in spec:
            results.append({
                "sku_id": sku_id,
                "spec": sku["spec"],
                "price": sku["price"],
                "currency": sku.get("currency", "CNY"),
                "product_id": sku["product_id"],
                "product_name": sku["product_name"],
                "stock": sku.get("stock", 0),
            })

    if not results:
        return [{"message": f"没有找到包含 '{spec_keyword}' 的 SKU"}]

    return results
