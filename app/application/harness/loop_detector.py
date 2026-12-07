# -*- coding: utf-8 -*-
"""loop_detector —— 循环不收敛检测（完整生产级设计 的 loop_detector.py）

问题：
    ReActConfig(max_iters) 只保证"不会无限跑"，但它是硬上限。
    模型在两个工具间反复横跳时，token 会一路烧到上限才停。
    本模块在**远早于上限**的位置发现打转，给模型一次自愈机会。

设计取舍：
    1. 不强制终止，只回一条收敛提示，由调用方注入 observation。
       硬终止会把"本来第 4 次调用就能成功"的正常重试也杀掉。
    2. 按会话隔离。多会话并发时会互相污染（A 会话的调用记录算到 B 头上）。
    3. 只比较最近 window 次已完成调用的参数与完整结果；翻页、换字段、业务值变化
       都视为不同取证。
"""
from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field
import hashlib
import json
from typing import Deque, Optional

# 同工具、同参数、同结果在窗口内出现达此次数时提示
DEFAULT_REPEAT_THRESHOLD = 3
# 滑动窗口长度
DEFAULT_WINDOW = 6

CONVERGE_HINT = (
    "检测到你已连续 {count} 次调用 {tool}，但仍未推进。"
    "请不要重复同一动作：要么换检索词或换工具，要么基于现有信息直接给买家结论；"
    "如果确实拿不到数据，就如实说明并给出替代建议。"
)

PROGRESS_HINT = (
    "近期对 {tool} 的相同参数调用已得到相同结果 {count} 次，没有新进展。"
    "请优先使用已有证据回答；确需补充时明确缺失字段，或按返回的下一页位置查询。"
)


def _fingerprint(value) -> str:
    """仅在内存中比较规范内容，不保存原文、不移除业务时间和证据引用。"""
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except (ValueError, TypeError):
            pass
    encoded = json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(encoded.encode()).hexdigest()


@dataclass
class LoopDetector:
    """按会话比较取证进展，不缓存或阻止工具执行。"""

    repeat_threshold: int = DEFAULT_REPEAT_THRESHOLD
    window: int = DEFAULT_WINDOW
    _calls: dict[str, Deque[str]] = field(
        default_factory=lambda: defaultdict(lambda: deque(maxlen=DEFAULT_WINDOW)),
    )
    _observations: dict[str, deque] = field(default_factory=dict)

    def observe(self, session_id: str, tool_name: str, arguments: dict,
                result, state: str) -> Optional[str]:
        """只比较已完成结果；同参数结果改变重置计数，翻页/换字段不误报。

        窗口内允许其他调用穿插，从而识别 A/B/A/B 的重复取证。
        这里只提示，不跳过工具、不复用旧库存、不重放写操作。

        Args:
            session_id: 会话 ID（按会话隔离）
            tool_name: 工具名（如 "product_search"）
            arguments: 工具参数（如 {"query": "黑色充电器"}）
            result: 工具返回值
            state: "success" / "error"

        Returns:
            如果检测到循环，返回提示文案；否则返回 None
        """
        if state not in {'success', 'error'}:
            return None

        self.record(session_id, tool_name)
        history = self._observations.get(session_id)
        if history is None or history.maxlen != self.window:
            history = self._observations[session_id] = deque(history or (), maxlen=self.window)

        request_key = _fingerprint(arguments)
        result_key = state + ':' + _fingerprint(result)

        # 在窗口里找"同工具 + 同参数 + 同结果"的次数
        repeat_count = 0
        for obs in history:
            if (obs.get("tool") == tool_name
                and obs.get("request_key") == request_key
                and obs.get("result_key") == result_key):
                repeat_count += 1

        history.append({
            "tool": tool_name,
            "request_key": request_key,
            "result_key": result_key,
        })

        if repeat_count >= self.repeat_threshold:
            return PROGRESS_HINT.format(tool=tool_name, count=repeat_count + 1)
        return None

    def record(self, session_id: str, tool_name: str) -> None:
        """记录工具调用（用于按工具名计数）。"""
        self._calls[session_id].append(tool_name)

    def check(self, session_id: str, tool_name: str) -> Optional[str]:
        """旧 API：按工具名计数（兼容用，推荐用 observe）。"""
        history = self._calls.get(session_id, deque(maxlen=self.window))
        count = sum(1 for t in history if t == tool_name)
        if count >= self.repeat_threshold:
            return CONVERGE_HINT.format(tool=tool_name, count=count)
        return None

    def reset(self, session_id: str) -> None:
        """会话结束时清理状态（防止内存泄漏）。"""
        self._calls.pop(session_id, None)
        self._observations.pop(session_id, None)


# ★ 全局单例
loop_detector = LoopDetector()
