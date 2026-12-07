# -*- coding: utf-8 -*-
"""
权限系统 —— 生产级设计 的 permissions.py

★ 设计：
  1. 只读工具（product_search / list_orders）：默认放行
  2. 写操作工具（create_order）：有 HITL 确认卡，直接放行
  3. 偏好工具（remember_preference）：默认放行（低风险）
  4. 危险工具（Bash/文件）：默认 ASK（需要人工确认）—— 我们没实现

★ 为什么这样设计？
  - 只读工具不会改变状态，安全，直接放行
  - 写操作工具有 HITL 确认卡（用户必须点"确认"才能执行），直接放行
  - 危险工具（Bash/文件）可能造成不可逆损害，必须人工确认
"""

from agentscope.agent import Agent
from agentscope.permission import PermissionBehavior, PermissionRule


# ★ 自动放行的工具（生产级设计 的 _AUTO_ALLOWED_TOOLS）
_AUTO_ALLOWED_TOOLS = (
    # 只读工具
    "product_search",
    "list_orders",
    "conversation_fact_lookup",
    "search_skus_by_spec",
    # 写操作工具（有 HITL 确认卡，用户必须点"确认"才能执行）
    "cancel_order",
    # 偏好工具（低风险）
    "remember_preference",
    "list_user_preferences",
    "forget_preference",
    # 派发工具
    "dispatch_search",
    "dispatch_trade",
)


def allow_business_tools(agent: Agent) -> Agent:
    """
    给 Agent 的权限上下文追加业务工具 allow 规则（幂等，兼容恢复的持久化状态）。

    :param agent: Agent 实例
    :return: 同一个 Agent（链式调用）
    """
    allow_rules = agent.state.permission_context.allow_rules

    for tool_name in _AUTO_ALLOWED_TOOLS:
        rules = allow_rules.setdefault(tool_name, [])
        # 如果已经有 projectSettings 来源的规则，跳过（幂等）
        if any(rule.source == "projectSettings" for rule in rules):
            continue
        rules.append(
            PermissionRule(
                tool_name=tool_name,
                rule_content=None,
                behavior=PermissionBehavior.ALLOW,
                source="projectSettings",
            ),
        )

    return agent
