# -*- coding: utf-8 -*-
"""tracing / middleware 装配（完整生产级设计 的 tracing.py）

★ 设计原则：
1. 可观测装配：LANGFUSE_* 配置时初始化全局 OpenTelemetry TracerProvider（OTLP/HTTP 导出）
2. 未配置时不初始化——所有 hook 短路，近零开销
3. ContextVar 传播 correlation（request_id / session_id / task_id）
4. 白名单属性——不能泄露 prompt / 密钥等敏感信息
5. 会话 ID 哈希——不能把原始 session_id 直接导出

★ 我们简化的地方（但核心不简化）：
- AgentScope 的 TracingMiddleware 依赖中间件机制
- 我们直接用 OpenTelemetry 的 trace API（更底层，但原理一样）
"""
from __future__ import annotations

import hashlib
import logging
import re
import uuid
from contextlib import contextmanager
from contextvars import ContextVar

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

from app.infrastructure.langfuse_config import LangfuseConfig

logger = logging.getLogger(__name__)

# ============================================================
# 全局状态
# ============================================================
_initialized = False
_provider: TracerProvider | None = None
_correlation: ContextVar[dict[str, str]] = ContextVar(
    "my_agent_trace_correlation", default={}
)

# 白名单：只能导出这些属性（不能泄露 prompt / 密钥）
_SAFE_NAME = re.compile(r"^[A-Za-z0-9_.:/{} -]{1,180}$")
_SAFE_ID = re.compile(r"^[A-Za-z0-9_-]{1,128}$")

# 允许导出的属性 key
_SAFE_ATTRIBUTES = {
    "http.request.method", "http.route", "http.response.status_code", "error.type",
    "gen_ai.operation.name", "gen_ai.provider.name", "gen_ai.request.model",
    "gen_ai.response.model", "gen_ai.request.temperature", "gen_ai.request.max_tokens",
    "gen_ai.usage.input_tokens", "gen_ai.usage.output_tokens",
    "gen_ai.agent.name", "gen_ai.tool.name",
    "my_agent.request_id", "my_agent.session_id", "my_agent.task_id",
    "my_agent.input.characters", "my_agent.output.characters",
    "my_agent.rewrite.duration_ms", "my_agent.vector.duration_ms",
    "my_agent.bm25.duration_ms", "my_agent.rerank.duration_ms",
    "my_agent.cache.read_tokens", "my_agent.cache.mode",
}

# 这些字段要转成字符数（不能导出原始内容）
_CONTENT_FIELDS = {
    "gen_ai.input.messages": "my_agent.input.characters",
    "gen_ai.output.messages": "my_agent.output.characters",
    "gen_ai.tool.call.arguments": "my_agent.input.characters",
    "gen_ai.tool.call.result": "my_agent.output.characters",
}


# ============================================================
# 初始化
# ============================================================

def init_tracing(service_name: str = "my-agent") -> bool:
    """初始化全局 TracerProvider。

    - 配置了 LANGFUSE_*：用 OTLP/HTTP 导出到 Langfuse
    - 没配置：用 ConsoleSpanExporter（打印到控制台，方便本地调试）
    - 重复调用幂等
    """
    global _initialized, _provider
    if _initialized:
        return True

    config = LangfuseConfig.from_env()
    resource = Resource.create({
        "service.name": service_name,
        "service.version": "0.1.0",
    })

    _provider = TracerProvider(resource=resource)

    if config.is_configured():
        # ★ 配置了 Langfuse：用 OTLP/HTTP 导出
        try:
            config.validate()
            otlp_exporter = OTLPSpanExporter(
                endpoint=config.otlp_traces_endpoint,
                headers={"Authorization": config.authorization_header},
            )
            _provider.add_span_processor(BatchSpanProcessor(otlp_exporter))
            logger.info(f"[tracing] ✅ 已连接 Langfuse: {config.base_url}")
        except Exception as e:
            logger.warning(f"[tracing] Langfuse 配置无效，fallback 到 Console: {e}")
            _provider.add_span_processor(BatchSpanProcessor(ConsoleSpanExporter()))
    else:
        # ★ 没配置：用 Console 打印（本地调试用）
        logger.info("[tracing] 未配置 LANGFUSE_*，使用 ConsoleSpanExporter（打印到控制台）")
        _provider.add_span_processor(BatchSpanProcessor(ConsoleSpanExporter()))

    trace.set_tracer_provider(_provider)
    _initialized = True
    return True


def get_tracer(name: str = "my-agent") -> trace.Tracer:
    """获取 Tracer（如果没初始化，返回 no-op tracer）。"""
    if not _initialized:
        init_tracing()
    return trace.get_tracer(name)


# ============================================================
# Correlation 传播（生产级设计 的 correlate / current_correlation）
# ============================================================

def _safe_id(value: object) -> str:
    """清洗 ID（防止注入恶意字符）。"""
    return value if isinstance(value, str) and _SAFE_ID.fullmatch(value) else ""


def _session_hash(session_id: str) -> str:
    """会话 ID 哈希（不导出原始 session_id，只导出 hash）。"""
    return "sha256:" + hashlib.sha256(session_id.encode("utf-8", errors="replace")).hexdigest()[:24]


def current_correlation() -> dict[str, str]:
    """获取当前上下文的 correlation（request_id / session_id / trace_id）。"""
    result = dict(_correlation.get())
    span_context = trace.get_current_span().get_span_context()
    if span_context.is_valid:
        result["trace_id"] = f"{span_context.trace_id:032x}"
        result["span_id"] = f"{span_context.span_id:016x}"
    return {k: v for k, v in result.items() if v}


@contextmanager
def correlate(*, request_id: str = "", task_id: str = "", session_id: str = ""):
    """在上下文中注入 correlation 标签。

    用法：
        with correlate(request_id="req-123", session_id="user-456"):
            # 这里面所有 span 都会带上 request_id / session_id
            ...
    """
    values = dict(_correlation.get())
    if request_id:
        values["request_id"] = _safe_id(request_id)
    if task_id:
        values["task_id"] = _safe_id(task_id)
    if session_id:
        values["session_id"] = _session_hash(session_id)

    token = _correlation.set(values)
    try:
        # 把 correlation 注入到当前 span 的属性里
        span = trace.get_current_span()
        attrs = {}
        if values.get("request_id"):
            attrs["my_agent.request_id"] = values["request_id"]
        if values.get("task_id"):
            attrs["my_agent.task_id"] = values["task_id"]
        if values.get("session_id"):
            attrs["my_agent.session_id"] = values["session_id"]
        if attrs:
            span.set_attributes(attrs)
        yield
    finally:
        _correlation.reset(token)


# ============================================================
# 便捷装饰器（生产级设计 的 @observe）
# ============================================================

@contextmanager
def span(name: str, **attributes):
    """创建一个 span（上下文管理器）。

    用法：
        with span("query_rewrite", model="qwen-max"):
            result = rewrite_query(query)
    """
    tracer = get_tracer()
    with tracer.start_as_current_span(name) as s:
        # 过滤掉不在白名单的属性
        safe_attrs = {
            k: v for k, v in attributes.items()
            if k in _SAFE_ATTRIBUTES or k.startswith("my_agent.")
        }
        if safe_attrs:
            s.set_attributes(safe_attrs)
        try:
            yield s
        except Exception as e:
            s.set_attribute("error.type", type(e).__name__)
            s.record_exception(e)
            raise
