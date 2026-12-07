# -*- coding: utf-8 -*-
"""
子 Agent 工厂 —— 生产级设计 的 search_agent.py + trade_agent.py

★ 多 Agent 设计（生产级设计 真实架构）：
  主 Agent（ShopAgent）持有全部业务工具 + 2 个 dispatch 工具：
    - 简单任务 → 主 Agent 自己调工具干完
    - 复杂任务 → 派发 SearchAgent / TradeAgent

  只有 2 个子 Agent（没有 MemoryAgent！）：
    - SearchAgent：只管搜索（product_search）
    - TradeAgent：只管订单查询（list_orders，读操作）

  ★ 关键权衡（面试能讲）：
    记忆工具（remember/list/forget_preference）是主 Agent 直接持的普通工具，
    不需要派发——因为记忆操作不是"复杂任务"，LLM 直接调就行。

    TradeAgent 只做读操作（list_orders），不做写操作（create_order）。
    因为 create_order 触发 HITL（RequireUserConfirmEvent），
    如果在子 Agent 内部触发，主 Agent 看不到这个事件，HITL 会失效。
    所以 create_order 留在主 Agent 直接持——HITL 才能跨 Agent 工作。
"""

import os
from agentscope.agent import Agent, ReActConfig
from agentscope.model import OpenAIChatModel
from agentscope.credential._openai import OpenAICredential
from agentscope.tool import Toolkit, FunctionTool
from dotenv import load_dotenv

from app.domain.tools import (
    product_search,
    list_orders,
)

load_dotenv()

# ★ 共享同一个模型配置（真实项目可以给不同子 Agent 配不同模型）
def _build_model():
    return OpenAIChatModel(
        model=os.getenv("LLM_MODEL", "qwen-max"),
        credential=OpenAICredential(
            api_key=os.getenv("LLM_API_KEY"),
            base_url=os.getenv("LLM_BASE_URL"),
        ),
    )


# ============================================================
# ① SearchAgent：只管搜索（读操作）
# ============================================================
SEARCH_SYSTEM_PROMPT = """你是商品搜索专家。
你的唯一职责是根据用户需求搜索商品。
你只能使用 product_search 工具。
搜索时要：
  - 把用户需求转成合适的关键词
  - 善用价格上限过滤
  - 返回结果时简明列出商品名/价格/特点
不要做下单、查订单、记偏好等其他事——那些是主助手的职责。"""


def build_search_agent() -> Agent:
    """构建搜索子 Agent（每次调用新建实例，上下文隔离）。"""
    return Agent(
        name="SearchAgent",
        system_prompt=SEARCH_SYSTEM_PROMPT,
        model=_build_model(),
        toolkit=Toolkit(tools=[FunctionTool(product_search)]),
        react_config=ReActConfig(max_iters=5),
    )


# ============================================================
# ② TradeAgent：只管订单查询（读操作）
# ============================================================
TRADE_SYSTEM_PROMPT = """你是订单查询专家。
你的职责是查询用户的订单。
你只能使用 list_orders 工具。
注意：
  - 你只做查询，不做下单（下单是主助手的职责，会触发用户确认）
  - 返回订单号、商品名、金额等关键信息"""


def build_trade_agent() -> Agent:
    """构建交易子 Agent（只做读操作）。"""
    return Agent(
        name="TradeAgent",
        system_prompt=TRADE_SYSTEM_PROMPT,
        model=_build_model(),
        toolkit=Toolkit(tools=[FunctionTool(list_orders)]),
        react_config=ReActConfig(max_iters=5),
    )
