# -*- coding: utf-8 -*-
"""
查询改写（Query Understanding）—— 结合对话上下文的改写

★ 为什么需要上下文？
  单轮改写处理不了指代性 query：
    用户第一轮："找个 200 元以内的背包"
    用户第二轮："那第一款多少钱？"
    单轮改写：LLM 不知道"第一款"指哪个 → 改写失败

  上下文改写：LLM 看到历史对话 → "第一款" = 之前搜索结果的第一个 → 改写成"迪卡侬 20L 背包 价格"

★ 实现方式：
  加一个全局变量 _CURRENT_CHAT_HISTORY，由 server.py 在每次请求时设置。
  rewrite_query 自动读这个全局变量，把历史对话 + 当前 query 一起喂给 LLM。
"""

import os
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

_client = OpenAI(
    api_key=os.getenv("LLM_API_KEY"),
    base_url=os.getenv("LLM_BASE_URL"),
)

# ★ 全局变量：当前对话历史（由 server.py 在每次请求时设置）
_CURRENT_CHAT_HISTORY: list[dict] = []


def set_current_chat_history(history: list[dict]):
    """server.py 在每次请求时调用，告诉改写函数"当前对话历史是什么"。"""
    global _CURRENT_CHAT_HISTORY
    _CURRENT_CHAT_HISTORY = history


REWRITE_PROMPT = """你是电商搜索专家。把用户的口语化需求改写成"适合向量检索的关键词"。

【对话历史】（如果当前 query 包含指代，根据历史对话推断指什么）：
{chat_history}

【当前用户需求】：{user_query}

【改写规则】：
1. 输出 2-3 个关键词（用空格分隔）
2. 关键词要"具体"（商品名、品类），不要"抽象"（感受、场景）
3. 如果当前 query 包含指代（如"那一款"、"它"、"第一款"），根据历史对话推断指什么，输出具体商品名

【例子】：
  历史：用户说"找个背包"，助手推荐了"迪卡侬 20L 背包"、"北面 30L 背包"
  当前："那第一款多少钱？"
  输出：迪卡侬 20L 背包 价格

  历史：用户说"找个耳机"，助手推荐了"索尼降噪耳机"
  当前："它有什么特点？"
  输出：索尼降噪耳机 特点

  历史：（空）
  当前："我想去徒步"
  输出：户外背包 登山包

输出关键词："""


# ★ 技能目录（生产级设计 的 skill_catalog）
# 告诉 LLM 每个工具什么时候用，避免瞎改写
SKILL_CATALOG = """
【工具使用指南】（改写时参考，输出关键词要符合这些工具的能力）：
1. product_search：按关键词搜索商品（支持品牌、品类、价格过滤）
   适用：用户说"找个背包"、"200 元以内的耳机"
2. search_skus_by_spec：按 SKU 规格查询（颜色、库存、SKU 价格）
   适用：用户说"黑色 SKU"、"月光白"、"库存充足"
3. list_orders：查订单（不召回商品，跳过改写）
4. remember_preference / list_user_preferences：偏好记忆（不召回商品，跳过改写）
5. dispatch_search：派发复杂对比任务（输出关键词要保留对比维度）

改写规则补充：
- 用户说"黑色"、"白色"、"蓝色" → 输出关键词要包含颜色
- 用户说"X 元以内" → 输出关键词要包含价格数字
- 用户说"不要 X" → 输出关键词要排除 X（但不能完全否定召回）
"""


def rewrite_query(user_query: str) -> str:
    """
    把用户口语化需求改写成"适合向量检索的关键词"（结合对话上下文）。

    :param user_query: 用户原始需求（如"那第一款多少钱？"）
    :return: 改写后的关键词（如"迪卡侬 20L 背包 价格"）
    """
    result = rewrite_query_with_usage(user_query)
    return result["rewritten"]


def rewrite_query_with_usage(user_query: str, enable_cache: bool = False, inject_skills: bool = False) -> dict:
    """
    带 token 统计的改写（供评测用）。

    :param user_query: 用户原始需求
    :param enable_cache: 是否开启百炼隐式上下文缓存
    :param inject_skills: 是否在 prompt 末尾注入技能目录（工具使用指南）
    :return: {
        "rewritten": 改写后的关键词,
        "input_tokens": 输入 token 数,
        "output_tokens": 输出 token 数,
        "total_tokens": 总 token 数,
        "cache_read_tokens": 命中缓存的 token 数,
        "elapsed_ms": 耗时 ms,
    }
    """
    # ① 格式化对话历史（最近 3 轮，避免 prompt 太长）
    recent_history = _CURRENT_CHAT_HISTORY[-6:]  # 最近 3 轮（user + assistant 各算一条）
    history_text = "\n".join([
        f"{'用户' if m.get('role') == 'user' else '助手'}：{m.get('content', '')}"
        for m in recent_history
    ]) if recent_history else "（无历史对话）"

    # ② 喂给 LLM 改写
    prompt = REWRITE_PROMPT.format(
        chat_history=history_text,
        user_query=user_query,
    )

    # ★ 如果开启技能注入，把 SKILL_CATALOG 追加到 prompt 末尾
    if inject_skills:
        prompt = prompt + "\n" + SKILL_CATALOG

    import time
    start = time.monotonic()

    # ★ 加 span 埋点（生产级设计 的 gen_ai.operation.name）
    from app.infrastructure.tracing import span
    with span(
        "query_rewrite",
        **{
            "gen_ai.operation.name": "chat",
            "gen_ai.provider.name": "dashscope",
            "gen_ai.request.model": os.getenv("LLM_MODEL", "qwen-max"),
            "gen_ai.request.temperature": 0.3,
            "my_agent.input.characters": len(prompt),
            "my_agent.cache.mode": "implicit" if enable_cache else "none",
        }
    ):
        try:
            # ★ 根据是否开启缓存，构造不同的请求参数
            create_kwargs = {
                "model": os.getenv("LLM_MODEL", "qwen-max"),
                "messages": [
                    {"role": "user", "content": prompt}
                ],
                "temperature": 0.3,
                "max_tokens": 50,
            }

            # 如果开启隐式缓存，加 extra_body（百炼专属参数）
            if enable_cache:
                create_kwargs["extra_body"] = {
                    "prompt_cache_options": {"mode": "implicit"}
                }

            response = _client.chat.completions.create(**create_kwargs)
            elapsed_ms = (time.monotonic() - start) * 1000
            rewritten = response.choices[0].message.content.strip()

            # ★ 提取 token 用量
            usage = response.usage
            input_tokens = getattr(usage, 'prompt_tokens', 0) or 0
            output_tokens = getattr(usage, 'completion_tokens', 0) or 0
            total_tokens = getattr(usage, 'total_tokens', 0) or 0

            # ★ 提取缓存命中 token
            cache_read_tokens = 0
            if hasattr(usage, 'prompt_tokens_details'):
                cache_read_tokens = getattr(usage.prompt_tokens_details, 'cached_tokens', 0) or 0
            elif hasattr(usage, 'completion_tokens_details'):
                cache_read_tokens = getattr(usage.completion_tokens_details, 'cached_tokens', 0) or 0

            # ★ 把 token 用量写到 span 属性
            from opentelemetry import trace
            current_span = trace.get_current_span()
            current_span.set_attribute("gen_ai.usage.input_tokens", input_tokens)
            current_span.set_attribute("gen_ai.usage.output_tokens", output_tokens)
            current_span.set_attribute("my_agent.cache.read_tokens", cache_read_tokens)
            current_span.set_attribute("my_agent.output.characters", len(rewritten))

            # 如果 LLM 返回空或异常，fallback 到原始 query
            if not rewritten or len(rewritten) > 100:
                return {
                    "rewritten": user_query,
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                    "total_tokens": total_tokens,
                    "cache_read_tokens": cache_read_tokens,
                    "elapsed_ms": elapsed_ms,
                }
            return {
                "rewritten": rewritten,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "total_tokens": total_tokens,
                "cache_read_tokens": cache_read_tokens,
                "elapsed_ms": elapsed_ms,
            }
        except Exception as e:
            # 改写失败不阻塞主流程，fallback 到原始 query
            print(f"[query_rewrite] 改写失败，fallback 到原始 query: {e}")
            return {
            "rewritten": user_query,
            "input_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0,
            "cache_read_tokens": 0,
            "elapsed_ms": (time.monotonic() - start) * 1000,
        }
