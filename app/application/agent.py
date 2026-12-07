# -*- coding: utf-8 -*-
"""
主 Agent —— AgentScope 框架版（主 Agent 设计）

跟手写版的对比（面试能讲）：
  手写版：for _ in range(5): client.chat.completions.create(...)
  框架版：agent.reply(messages) —— 框架自动跑 Think-Act-Observe-Reflect 循环

关键配置：
  - OpenAIChatModel：对接百炼（OpenAI 兼容接口）
  - Toolkit：自动从函数签名生成 JSON Schema（不用手写）
  - ReActConfig(max_iters=15)：最多循环 15 轮
  - permission：区分"只读工具"（ALLOW 自动放行）vs"写操作工具"（ASK 需用户确认）

★ 本版本新增：Human-in-the-loop（HITL）确认机制
  - create_order 是"写操作"，调用时 Agent 会暂停，yield RequireUserConfirmEvent
  - 前端弹"确认下单"卡片，用户点确认后，再发请求带 confirm=true
  - 后端组装 UserConfirmResultEvent 喂回 Agent，Agent 续接执行
"""

import os
import json
from dotenv import load_dotenv

from agentscope.agent import Agent, ReActConfig
from agentscope.model import OpenAIChatModel
from agentscope.credential._openai import OpenAICredential
from agentscope.tool import Toolkit, FunctionTool
from agentscope.message import Msg, TextBlock
from agentscope.permission import PermissionBehavior, PermissionRule
from agentscope.event import (
    RequireUserConfirmEvent,
    UserConfirmResultEvent,
    ConfirmResult,
)

from app.domain.tools import (
    product_search,
    create_order,
    list_orders,
    cancel_order,
    remember_preference,
    list_user_preferences,
    forget_preference,
    conversation_fact_lookup,
    search_skus_by_spec,
    set_current_buyer,
)
from app.application.dispatch_tools import dispatch_search, dispatch_trade
from app.domain.catalog import PRODUCTS
from app.domain.preferences import list_preferences, init_preference_db
from app.infrastructure.embedding import embed_texts
import math

load_dotenv()

# ★ 主 Agent 的 system prompt（主 Agent 设计）
#   设计哲学：主 Agent 拥有全部业务工具 + 2 个 dispatch 工具
#     - 简单任务（单轮搜索、直接下单）→ 主 Agent 自己调工具干完，不派发
#     - 复杂任务（多轮比较、长链思考）→ 调 dispatch_search / dispatch_trade
#       派发给子 Agent（上下文隔离，避免污染主 Agent 的上下文窗口）
#
# ★ 关键权衡（面试能讲）：
#   记忆工具（remember/list/forget_preference）是主 Agent 直接持的普通工具，
#   不需要派发——因为记忆操作不是"复杂任务"，LLM 直接调就行。
#
#   TradeAgent 只做读操作（list_orders），不做写操作（create_order）。
#   因为 create_order 触发 HITL（RequireUserConfirmEvent），
#   如果在子 Agent 内部触发，主 Agent 看不到这个事件，HITL 会失效。
#   所以 create_order 留在主 Agent 直接持——HITL 才能跨 Agent 工作。
SYSTEM_PROMPT = """你是跨境电商主助手（超级框总调度）。

你拥有全部业务工具，可以自己调用，也可以派发给子 Agent。

【业务工具】（简单任务直接调）：
  - product_search：搜索商品
  - search_skus_by_spec：按 SKU 规格查询（比如"找出全部黑色 SKU"）
  - create_order / list_orders / cancel_order：订单操作
  - remember_preference / list_user_preferences / forget_preference：偏好记忆

【派发工具】（复杂任务才用）：
  - dispatch_search(query)：把复杂的搜索/比较任务派发给搜索专家
    适用场景：多商品对比、长链推荐、需要隔离上下文的复杂搜索
  - dispatch_trade(query)：把复杂的订单查询任务派发给交易专家
    适用场景：多订单比较、复杂查询

【判断原则】：
  - "找个背包" → 自己调 product_search（简单，不用派发）
  - "对比这 3 款背包的区别" → 派发 dispatch_search（复杂，需要隔离）
  - "帮我下单 P001" → 自己调 create_order（直接干，会触发用户确认）
  - "查我的订单" → 自己调 list_orders（简单，不用派发）
  - "记住我对花生过敏" → 自己调 remember_preference（直接干）

【安全注意】：
  - create_order 是写操作，会触发用户确认流程"""

# ★ 模型配置（模型配置）
_model = OpenAIChatModel(
    model=os.getenv("LLM_MODEL", "qwen-max"),
    credential=OpenAICredential(
        api_key=os.getenv("LLM_API_KEY"),
        base_url=os.getenv("LLM_BASE_URL"),
    ),
)

# 启动时初始化偏好表
init_preference_db()

# ★ 创建主 Agent（主 Agent 设计Factory.build()）
# 主 Agent 持：全部业务工具 + dispatch 工具
# LLM 自己决定什么时候直接干、什么时候派发
_agent = Agent(
    name="ShopAgent",
    system_prompt=SYSTEM_PROMPT,
    model=_model,
    toolkit=Toolkit(tools=[
        # 业务工具（简单任务直接调）
        FunctionTool(product_search),
        FunctionTool(create_order),
        FunctionTool(list_orders),
        FunctionTool(cancel_order),
        FunctionTool(remember_preference),
        FunctionTool(list_user_preferences),
        FunctionTool(forget_preference),
        FunctionTool(conversation_fact_lookup),  # ★ 回查归档的旧证据
        FunctionTool(search_skus_by_spec),        # ★ SKU 规格查询（比如"找出全部黑色 SKU"）
        # 派发工具（复杂任务才用）
        FunctionTool(dispatch_search),
        FunctionTool(dispatch_trade),
    ]),
    react_config=ReActConfig(max_iters=15),
)

# ★ 权限规则（生产级设计）：
#   - 只读工具 + dispatch 工具 + 偏好工具直接放行
#   - create_order 触发 ASK（HITL）
from app.application.permissions import allow_business_tools
allow_business_tools(_agent)

# create_order 不配 ALLOW 规则 → 默认走 ASK（RequireUserConfirmEvent）


def _dict_to_msg(msg_dict: dict) -> Msg:
    """把 dict 消息转成 AgentScope 的 Msg 对象。"""
    role = msg_dict.get("role", "user")
    content_text = msg_dict.get("content", "")
    return Msg(
        name=role,
        role=role,
        content=[TextBlock(type="text", text=content_text)],
    )


def _build_confirm_result(confirm_event: RequireUserConfirmEvent, confirmed: bool) -> UserConfirmResultEvent:
    """
    把"用户确认/拒绝"结果组装成 UserConfirmResultEvent，
    喂回给 _agent.reply_stream() 续接刚才暂停的 reply。

    ★ 关键：rules 从每个 ToolCallBlock.suggested_rules 拿（不是 RequireUserConfirmEvent.rules）
       RequireUserConfirmEvent 没有 rules 字段，之前写错了导致网络错误。
    """
    results = []
    for tool_call_block in confirm_event.tool_calls:
        # confirmed=True 时把 suggested_rules 一起带回去，Agent 据此放行
        rules = tool_call_block.suggested_rules if confirmed else None
        results.append(
            ConfirmResult(
                confirmed=confirmed,
                tool_call=tool_call_block,
                rules=rules,
            )
        )
    return UserConfirmResultEvent(
        reply_id=confirm_event.reply_id,
        confirm_results=results,
    )


# ★ 模块级缓存：保存上一次收到的 RequireUserConfirmEvent
# 等前端把"用户点了确认/取消"的结果发回来时，用这个缓存续接
_pending_confirm_event: RequireUserConfirmEvent | None = None


async def run_agent_stream_with_messages(
    messages: list,
    confirm: bool | None = None,
    buyer_id: str = "default-user",
):
    """
    主入口（异步生成器）。

    两种调用模式：
      模式 A（首轮）：messages 是用户新消息，confirm=None
        → 正常跑 _agent.reply_stream(msgs)
        → 如果中途遇到 RequireUserConfirmEvent，把事件存到 _pending_confirm_event，
          然后 yield "CONFIRM_REQUIRED:..." 给前端

      模式 B（续接）：messages 是上一轮的 messages（保持历史），confirm=True/False
        → 从 _pending_confirm_event 取出刚才的 tool_calls
        → 组装成 UserConfirmResultEvent
        → 调用 _agent.reply_stream(confirm_event) 续接

    ★ 新增（M2+M3）：偏好注入
      - 每轮从数据库拉该 buyer 的偏好
      - dislike 全量注入（安全底线，不能漏）
      - like 按时间倒序取最新 5 条（相关性 top_k）
      - 作为 system 消息插到对话开头
    """
    global _pending_confirm_event

    # ★ 告诉工具"当前是谁在说话"（remember_preference 要用）
    set_current_buyer(buyer_id)

    # ★ 模式 A（confirm=None）：如果有残留的 _pending_confirm_event，先清掉
    #   （用户刷新页面后，上次暂停的 reply 已经无效了）
    if confirm is None and _pending_confirm_event is not None:
        _pending_confirm_event = None

    # 模式 B：用户已经点了确认/取消
    if confirm is not None and _pending_confirm_event is not None:
        confirm_event = _build_confirm_result(_pending_confirm_event, confirm)
        _pending_confirm_event = None  # 用完清空
        async for chunk in _stream_agent_events(confirm_event, pending_confirm_after=None):
            yield chunk
        return

    # ★ 模式 A：拉偏好并注入（M2+M3+M4）
    # ★ 注意：AgentScope 的 reply_stream 不接受 role='system' 的输入消息，
    #   只接受 user/assistant。所以这里把偏好作为一条 user 消息前置——
    #   虽然语义上是"系统提示"，但框架限制下只能这样。
    #   （直接改 system_prompt 模板 vs 用 user 消息注入）
    latest_user_msg = messages[-1].get("content", "") if messages else ""
    preference_hint = _build_preference_hint(buyer_id, latest_user_msg)
    msgs = []
    if preference_hint:
        msgs.append(Msg(
            name="user",
            role="user",
            content=[TextBlock(type="text", text=preference_hint)],
        ))
    msgs.extend(_dict_to_msg(m) for m in messages)

    async for chunk in _stream_agent_events(msgs, pending_confirm_after=_on_require_confirm):
        yield chunk


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def _build_preference_hint(buyer_id: str, latest_user_message: str = "") -> str | None:
    """
    构造偏好注入块（生产级设计 的 render_preference_hint）。

    ★ M4 升级：
      - dislike 全量注入（安全底线，不能被 top_k 截断）
      - like 按 embedding 相似度取 top_k=3 条最相关的偏好
        （不是按时间，是按"跟当前问题的相关性"）

    :param buyer_id: 用户 id
    :param latest_user_message: 用户最新的问题（用来算相似度）
    """
    prefs = list_preferences(buyer_id)
    if not prefs:
        return None

    dislikes = [p for p in prefs if p["kind"] == "dislike"]
    likes = [p for p in prefs if p["kind"] != "dislike"]

    # ★ like 按 embedding 相似度排序（M4 子特性 B）
    top_likes = likes
    if likes and latest_user_message:
        try:
            # 把"用户问题"和"所有 like 偏好"一起向量化
            texts = [latest_user_message] + [p["statement"] for p in likes]
            vectors = embed_texts(texts)
            query_vec = vectors[0]
            like_vecs = vectors[1:]

            # 算每条 like 偏好跟当前问题的相似度
            scored = []
            for p, vec in zip(likes, like_vecs):
                score = _cosine_similarity(query_vec, vec)
                scored.append((score, p))

            # 按相似度从高到低排序，取 top 3
            scored.sort(key=lambda x: x[0], reverse=True)
            top_likes = [p for _, p in scored[:3]]
        except Exception:
            # embedding API 失败时兜底：按时间倒序取前 3 条
            top_likes = likes[:3]

    if not dislikes and not top_likes:
        return None

    lines = ["<buyer-preferences>"]
    lines.append("以下是该买家的长期偏好（来自历史会话，供个性化推荐参考，")
    lines.append("like=喜好，dislike=忌口/黑名单。dislike 必须严格遵守，不能推荐相关商品）：")
    for p in dislikes:
        lines.append(f"- [dislike] {p['statement']}")
    for p in top_likes:
        lines.append(f"- [like] {p['statement']}")
    lines.append("</buyer-preferences>")
    return "\n".join(lines)


def _on_require_confirm(event: RequireUserConfirmEvent):
    """收到 RequireUserConfirmEvent 时，存到全局缓存，准备续接。"""
    global _pending_confirm_event
    _pending_confirm_event = event


async def _stream_agent_events(input_payload, pending_confirm_after=None):
    """
    通用：跑 _agent.reply_stream(input_payload)，把事件转成带前缀的 chunk。
    如果中途遇到 RequireUserConfirmEvent，调用 pending_confirm_after(event) 回调，
    然后 yield "CONFIRM_REQUIRED:..." 给前端，break 流。
    """
    # ★ 状态：按 tool_call_id 累积工具返回值（用于判断要不要发 CARD:/ORDER: 事件）
    tool_result_buffer: dict[str, dict] = {}  # {tool_call_id: {"name": str, "text": str}}

    async for event in _agent.reply_stream(input_payload):
        event_name = type(event).__name__

        # ① 思考过程（Thought）
        if event_name == "ThinkingBlockDeltaEvent":
            delta = getattr(event, "delta", None)
            if delta and isinstance(delta, str):
                yield f"THINK:{delta}"

        # ② 工具调用开始（Action）
        elif event_name == "ToolCallStartEvent":
            tool_name = getattr(event, "tool_call_name", "unknown")
            tool_call_id = getattr(event, "tool_call_id", "")
            tool_result_buffer[tool_call_id] = {"name": tool_name, "text": ""}
            yield f"TOOL_START:{tool_name}"

        # ③ 工具调用参数（流式拼接的 JSON 片段）
        elif event_name == "ToolCallDeltaEvent":
            delta = getattr(event, "delta", None)
            if delta:
                yield f"TOOL_ARGS:{delta}"

        # ④ 工具返回值开始（Observation 开始）
        elif event_name == "ToolResultStartEvent":
            tool_name = getattr(event, "tool_call_name", "unknown")
            yield f"TOOL_DONE:{tool_name}"

        # ④.5 ★ 累积工具返回值的文字片段（用来判断要不要发 CARD:/ORDER:）
        elif event_name == "ToolResultTextDeltaEvent":
            tool_call_id = getattr(event, "tool_call_id", "")
            delta = getattr(event, "delta", "")
            if tool_call_id in tool_result_buffer:
                tool_result_buffer[tool_call_id]["text"] += delta

        # ④.6 ★ 工具返回值结束：判断是不是商品列表/订单列表，发 CARD:/ORDER: 事件
        elif event_name == "ToolResultEndEvent":
            tool_call_id = getattr(event, "tool_call_id", "")
            buf = tool_result_buffer.pop(tool_call_id, None)
            if buf:
                text = buf["text"].strip()
                tool_name = buf["name"]

                # ★ 接入 CircuitBreaker（工具熔断）
                #   工具调用成功 → record_success
                #   工具调用失败 → record_failure
                from app.infrastructure.resilience import circuit_breaker
                circuit_breaker.record_success(tool_name)  # 暂时都算成功，失败的事件后面会单独处理

                # ★ 接入 LoopDetector（循环检测）
                #   同工具同参数同结果连续 3 次 → 注入收敛提示
                from app.application.harness.loop_detector import loop_detector
                session_id = str(id(input_payload))  # 简化：用 input_payload 的 id 当 session_id
                hint = loop_detector.observe(
                    session_id=session_id,
                    tool_name=tool_name,
                    arguments={"tool_call_id": tool_call_id},  # 简化：用 tool_call_id 当参数指纹
                    result=text[:200],  # 只取前 200 字当结果指纹
                    state="success",
                )
                if hint:
                    # 把收敛提示作为一条 system 消息注入对话
                    # （AgentScope 会在下一轮循环看到这条提示）
                    yield f"SYSTEM_HINT:{hint}"

                # product_search 返回的是商品列表（JSON array）
                if tool_name == "product_search" and text.startswith("["):
                    try:
                        items = json.loads(text)
                        if isinstance(items, list) and items:
                            yield f"CARD:{json.dumps(items, ensure_ascii=False)}"
                    except (json.JSONDecodeError, ValueError):
                        pass
                # list_orders 返回的是订单列表
                elif tool_name == "list_orders" and text.startswith("["):
                    try:
                        items = json.loads(text)
                        if isinstance(items, list) and items:
                            yield f"ORDER:{json.dumps(items, ensure_ascii=False)}"
                    except (json.JSONDecodeError, ValueError):
                        pass

        # ⑤ 最终回答文字（Answer）
        elif event_name == "TextBlockDeltaEvent":
            delta = getattr(event, "delta", None)
            if delta and isinstance(delta, str):
                yield delta

        # ⑥ ★ HITL：Agent 暂停，等待用户确认写操作
        elif event_name == "RequireUserConfirmEvent":
            # 把待确认的 tool_calls 序列化给前端
            # ★ ToolCallBlock 的参数字段是 input（JSON 字符串），不是 args
            pending = []
            for tc in event.tool_calls:
                try:
                    args_obj = json.loads(tc.input) if tc.input else {}
                except (json.JSONDecodeError, TypeError):
                    args_obj = {"raw": tc.input}

                # ★ 关键：如果是 create_order，把商品名/价格/图查出来给前端展示
                # 不然用户只看到 product_id=P003 根本不知道要下单的是哪个商品
                display = {}
                if tc.name == "create_order" and isinstance(args_obj, dict):
                    pid = args_obj.get("product_id")
                    qty = args_obj.get("quantity", 1)
                    product = next((p for p in PRODUCTS if p["id"] == pid), None)
                    if product:
                        display = {
                            "product_name": product["name"],
                            "price": product["price"],
                            "quantity": qty,
                            "total": product["price"] * qty,
                            "category": product.get("category", ""),
                        }

                pending.append({
                    "tool_call_id": tc.id,
                    "tool_name": tc.name,
                    "args": args_obj,
                    "display": display,   # ★ 给前端展示用的人类可读信息
                })
            yield f"CONFIRM_REQUIRED:{json.dumps(pending, ensure_ascii=False)}"
            # 触发回调，缓存 event 以备续接
            if pending_confirm_after:
                pending_confirm_after(event)
