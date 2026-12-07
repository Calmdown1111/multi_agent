# -*- coding: utf-8 -*-
"""resilience —— 工具熔断（完整生产级设计 的 resilience.py）

问题：
    外部 API（百炼 embedding / rerank / LLM）偶尔会挂。
    如果不熔断，Agent 会一直重试同一个失败的工具，token 一路烧到上限。

方案：
    CircuitBreakerRegistry：每个工具一个熔断器
    - 连续失败 N 次 → 熔断（拒绝调用）
    - 冷却期 T 秒 → 半开（放一次探测）
    - 探测成功 → 关闭熔断
    - 探测失败 → 重新熔断

设计取舍：
    1. 本地进程内状态（不依赖 Redis，简化但核心逻辑完整）
    2. 只熔断外部 API 工具（product_search / query_rewrite / rerank）
    3. 熔断时给 Agent 一个提示，让它换工具或直接给结论
"""
from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Optional

DEFAULT_FAILURE_THRESHOLD = 3
DEFAULT_RESET_SECONDS = 60.0


@dataclass
class CircuitState:
    """单个工具的熔断状态。"""
    failure_count: int = 0
    opened_at: Optional[float] = None  # 熔断打开时刻（None = 关闭）

    @property
    def is_open(self) -> bool:
        """是否处于熔断状态。"""
        return self.opened_at is not None


@dataclass
class CircuitBreakerRegistry:
    """熔断器注册表（本地进程内状态）。

    用法：
        breaker = CircuitBreakerRegistry()
        if breaker.allow("product_search"):
            try:
                result = product_search(query)
                breaker.record_success("product_search")
            except Exception as e:
                breaker.record_failure("product_search")
        else:
            # 熔断中，直接给 fallback
    """

    failure_threshold: int = DEFAULT_FAILURE_THRESHOLD
    reset_seconds: float = DEFAULT_RESET_SECONDS
    _states: dict[str, CircuitState] = field(default_factory=lambda: defaultdict(CircuitState))

    def allow(self, tool_name: str, now: Optional[float] = None) -> bool:
        """是否允许调用该工具。

        - 关闭状态：允许
        - 熔断状态：检查冷却期是否过了
          - 没过冷却期：拒绝
          - 过了冷却期：半开放一次
        """
        state = self._states[tool_name]
        if not state.is_open:
            return True

        opened_at = state.opened_at
        if opened_at is None:
            return True

        elapsed = (now or time.time()) - float(opened_at)
        if elapsed < self.reset_seconds:
            return False  # 熔断中

        # 冷却期满：半开放一次（由 record_success/record_failure 决定下一步）
        return True

    def record_success(self, tool_name: str) -> None:
        """记录一次成功调用（重置失败计数）。"""
        state = self._states[tool_name]
        state.failure_count = 0
        state.opened_at = None

    def record_failure(self, tool_name: str) -> None:
        """记录一次失败调用（累加计数，达到阈值就熔断）。"""
        state = self._states[tool_name]
        state.failure_count += 1
        if state.failure_count >= self.failure_threshold:
            state.opened_at = time.time()

    def status(self, tool_name: str) -> dict:
        """查询工具的熔断状态（用于观测）。"""
        state = self._states[tool_name]
        return {
            "tool": tool_name,
            "failure_count": state.failure_count,
            "is_open": state.is_open,
            "opened_at": state.opened_at,
        }

    def reset(self, tool_name: Optional[str] = None) -> None:
        """重置熔断器（测试用）。"""
        if tool_name:
            self._states.pop(tool_name, None)
        else:
            self._states.clear()


# ★ 全局单例
circuit_breaker = CircuitBreakerRegistry()
