# -*- coding: utf-8 -*-
"""
派发工具 —— 主 Agent 通过这些工具调用子 Agent（生产级设计 的 task_dispatch_tool）

★ 设计：SubAgent as Tool 模式（生产级设计）
  主 Agent 持有全部业务工具 + 2 个 dispatch 工具：
    - 简单任务（单轮搜索、直接下单）→ 主 Agent 自己调工具干完，不派发
    - 复杂任务（多商品对比、长链比较）→ 调 dispatch_search / dispatch_trade 派发给子 Agent

★ 关键权衡（面试能讲）：
  TradeAgent 只做"读操作"（list_orders），不做"写操作"（create_order）。
  因为 create_order 触发 HITL（RequireUserConfirmEvent），
  如果在子 Agent 内部触发，主 Agent 看不到这个事件，HITL 会失效。
  所以 create_order 留在主 Agent 直接持——HITL 才能跨 Agent 工作。

  这是个经典的"多 Agent 职责分离 vs 跨 Agent 事件可见性"的权衡。
"""

from agentscope.message import Msg, TextBlock

from app.application.sub_agents import build_search_agent, build_trade_agent


async def _run_sub_agent_text(agent, user_query: str) -> str:
    """
    同步跑子 Agent，拿到最终文字输出。

    （子 Agent 内部也是流式的，但我们这里只取最终文字，
     不把中间过程透给前端——这是"派发"语义的简化）
    """
    msgs = [Msg(
        name="user",
        role="user",
        content=[TextBlock(type="text", text=user_query)],
    )]

    final_text = []
    async for event in agent.reply_stream(msgs):
        # 只收集最终回答文字（TextBlockDeltaEvent）
        if type(event).__name__ == "TextBlockDeltaEvent":
            delta = getattr(event, "delta", None)
            if delta:
                final_text.append(delta)

    return "".join(final_text)


async def dispatch_search(query: str) -> str:
    """
    把"复杂搜索/比较"的任务派发给 SearchAgent。

    适用场景（主 Agent 自己判断）：
      - 简单搜索"找个背包" → 主 Agent 直接调 product_search（不派发）
      - 复杂对比"对比这 3 款背包的区别" → 派发 SearchAgent（上下文隔离）

    :param query: 用户原始需求（自然语言）
    :return: SearchAgent 的最终回答文字
    """
    agent = build_search_agent()
    return await _run_sub_agent_text(agent, query)


async def dispatch_trade(query: str) -> str:
    """
    把"复杂订单查询"的任务派发给 TradeAgent。

    ★ 注意：TradeAgent 只做读操作（list_orders），不做写操作（create_order）。
      写操作（create_order）留在主 Agent 直接持，因为 HITL 必须在主 Agent 层面被捕获。

    适用场景：
      - 简单查询"查我的订单" → 主 Agent 直接调 list_orders（不派发）
      - 复杂比较"查我所有订单，比较哪个最值" → 派发 TradeAgent（上下文隔离）

    :param query: 用户原始需求（自然语言）
    :return: TradeAgent 的最终回答文字
    """
    agent = build_trade_agent()
    return await _run_sub_agent_text(agent, query)
