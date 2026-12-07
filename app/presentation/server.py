# -*- coding: utf-8 -*-
"""
Shop Agent 服务器

生产级设计-agent 的 app/presentation/server.py
接口：
  - GET  /health       健康检查
  - GET  /             聊天网页
  - POST /ag-ui/run    AG-UI 标准流式接口（前端正式用，支持 HITL 确认）
"""

from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse, FileResponse
import json as _json_std
import uuid
from pydantic import BaseModel, Field
from ag_ui.core import (
    RunStartedEvent,
    TextMessageStartEvent,
    TextMessageContentEvent,
    TextMessageEndEvent,
    RunFinishedEvent,
)
from ag_ui.encoder import EventEncoder

from app.application.agent import run_agent_stream_with_messages
from app.db import init_db
from app.infrastructure.query_rewrite import set_current_chat_history
from app.infrastructure.context_compaction import compress_history
from app.infrastructure.session_store import save_message, load_messages
from app.infrastructure.tracing import init_tracing, correlate, span, get_tracer

app = FastAPI(title="Shop Agent", version="1.0")

# ★ 启动时初始化 tracing（生产级设计 的 startup hook）
init_tracing(service_name="my-agent")


@app.on_event("startup")
def _startup():
    init_db()


# ★ 中间件：给每个 HTTP 请求创建根 span + 注入 request_id（生产级设计 的 correlation 传播）
@app.middleware("http")
async def add_request_id(request: Request, call_next):
    request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())[:8]

    # ★ 创建根 span：这样所有 query_rewrite / vector / bm25 都会自动挂到这个 trace 下
    tracer = get_tracer()
    with tracer.start_as_current_span(f"{request.method} {request.url.path}") as root_span:
        root_span.set_attribute("http.request.method", request.method)
        root_span.set_attribute("http.route", request.url.path)
        root_span.set_attribute("my_agent.request_id", request_id)

        with correlate(request_id=request_id, session_id=request.query_params.get("session_id", "")):
            response = await call_next(request)
            root_span.set_attribute("http.response.status_code", response.status_code)
            response.headers["X-Request-ID"] = request_id
            return response


@app.get("/health")
def health():
    return {"status": "ok", "message": "服务器活着"}


# ★ 会话历史加载 API（刷新页面时前端调）
@app.get("/api/session/{session_id}/messages")
def get_session_messages(session_id: str):
    """加载某会话的所有消息。"""
    messages = load_messages(session_id)
    return {"messages": messages}


@app.get("/")
def index():
    return FileResponse("app/presentation/static/index.html")


# ---- 自定义请求体（比 ag_ui 的 RunAgentInput 多了 confirm 字段）----

class ChatMessage(BaseModel):
    role: str
    content: str
    id: str | None = None


class AgUiRequestBody(BaseModel):
    """
    请求体：
      - thread_id / run_id: AG-UI 标准
      - messages: 完整对话历史（前端维护）
      - confirm: 新增字段。
          None（默认）= 首轮对话，正常跑
          True       = 用户点了"确认下单"，续接刚才暂停的 reply
          False      = 用户点了"取消"，拒绝刚才的工具调用
    """
    thread_id: str
    run_id: str
    messages: list[ChatMessage]
    confirm: bool | None = None


# ---- AG-UI 标准接口（生产级设计 的 /commerce/ag-ui/run）----

@app.post("/ag-ui/run")
def ag_ui_run(body: AgUiRequestBody):
    """
    标准 AG-UI 入口（带 HITL 支持）。
    """
    return StreamingResponse(
        ag_ui_generator(body),
        media_type="text/event-stream",
    )


async def ag_ui_generator(body: AgUiRequestBody):
    """
    async generator：把 Agent 内部事件转成 SSE 事件流。
    """
    encoder = EventEncoder()
    assistant_reply = ""  # ★ 累积助手回复（最后保存到 SQLite）
    assistant_cards = []  # ★ 累积商品卡 JSON（最后保存到 SQLite）

    # ★ 创建根 span：手动管理生命周期（StreamingResponse 流式时，中间件的 span 已经结束了）
    tracer = get_tracer()
    request_id = str(uuid.uuid4())[:8]
    root_span_cm = tracer.start_as_current_span("POST /ag-ui/run")
    root_span = root_span_cm.__enter__()
    root_span.set_attribute("http.request.method", "POST")
    root_span.set_attribute("http.route", "/ag-ui/run")
    root_span.set_attribute("my_agent.request_id", request_id)
    root_span.set_attribute("my_agent.session_id", body.thread_id)

    corr_cm = correlate(request_id=request_id, session_id=body.thread_id)
    corr_cm.__enter__()

    # ① 把前端传来的 messages 转成 dict 列表（agent.py 处理）
    messages = [{"role": m.role, "content": m.content} for m in body.messages]

    # ①.4 ★ 会话历史持久化：保存用户消息
    if messages:
        last_msg = messages[-1]
        if last_msg["role"] == "user":
            save_message(body.thread_id, "user", last_msg["content"])

    # ①.5 ★ 上下文压缩：两阶段压缩（归档旧工具正文 + LLM 摘要）
    messages = compress_history(messages, buyer_id=body.thread_id, session_id=body.run_id)

    # ①.6 ★ 把对话历史传给查询改写模块（让 rewrite_query 能看到上下文）
    set_current_chat_history(messages)

    # ② 按 AG-UI 顺序推事件
    yield encoder.encode(RunStartedEvent(thread_id=body.thread_id, run_id=body.run_id))
    yield encoder.encode(TextMessageStartEvent(message_id=f"msg-{body.run_id}"))

    # ③ 跑 Agent（带可选 confirm 参数 + buyer_id 偏好注入）
    #    buyer_id 用 thread_id——真实项目会从登录态取
    async for chunk in run_agent_stream_with_messages(
        messages, confirm=body.confirm, buyer_id=body.thread_id,
    ):
        # ★ 按前缀分发（agent.py 里我们已经把事件转成了带前缀的字符串）
        if chunk.startswith("THINK:"):
            delta = chunk[len("THINK:"):]
            yield f'data: {_json_std.dumps({"type": "THINK_CONTENT", "delta": delta}, ensure_ascii=False)}\n\n'

        elif chunk.startswith("TOOL_START:"):
            tool_name = chunk[len("TOOL_START:"):]
            yield f'data: {_json_std.dumps({"type": "TOOL_CALL_START", "tool": tool_name}, ensure_ascii=False)}\n\n'

        elif chunk.startswith("TOOL_ARGS:"):
            delta = chunk[len("TOOL_ARGS:"):]
            yield f'data: {_json_std.dumps({"type": "TOOL_ARGS_DELTA", "delta": delta}, ensure_ascii=False)}\n\n'

        elif chunk.startswith("TOOL_DONE:"):
            tool_name = chunk[len("TOOL_DONE:"):]
            yield f'data: {_json_std.dumps({"type": "TOOL_CALL_DONE", "tool": tool_name}, ensure_ascii=False)}\n\n'

        elif chunk.startswith("CONFIRM_REQUIRED:"):
            # ★ HITL：Agent 暂停，等待用户确认
            payload = chunk[len("CONFIRM_REQUIRED:"):]
            yield f'data: {_json_std.dumps({"type": "CONFIRM_REQUIRED", "pending": _json_std.loads(payload)}, ensure_ascii=False)}\n\n'

        elif chunk.startswith("CARD:") or chunk.startswith("ORDER:"):
            prefix, _, payload = chunk.partition(":")
            custom_type = "PRODUCT_CARD" if prefix == "CARD" else "ORDER_CARD"
            items = _json_std.loads(payload)
            assistant_cards.append({"type": custom_type, "items": items})  # ★ 累积商品卡
            yield f'data: {_json_std.dumps({"type": custom_type, "items": items}, ensure_ascii=False)}\n\n'

        else:
            # 普通文字 → 标准 TEXT_MESSAGE_CONTENT
            assistant_reply += chunk  # ★ 累积助手回复
            yield encoder.encode(TextMessageContentEvent(
                message_id=f"msg-{body.run_id}", delta=chunk,
            ))

    yield encoder.encode(TextMessageEndEvent(message_id=f"msg-{body.run_id}"))
    yield encoder.encode(RunFinishedEvent(thread_id=body.thread_id, run_id=body.run_id))

    # ①.7 ★ 会话历史持久化：保存助手回复 + 商品卡 JSON
    if assistant_reply:
        cards_json = _json_std.dumps(assistant_cards, ensure_ascii=False) if assistant_cards else None
        save_message(body.thread_id, "assistant", assistant_reply, cards_json=cards_json)

    # ★ 关闭根 span 和 correlation（一定要在 yield 完所有内容后）
    corr_cm.__exit__(None, None, None)
    root_span_cm.__exit__(None, None, None)
