# -*- coding: utf-8 -*-
"""
上下文压缩 —— 生产级设计 的两阶段压缩

★ 阶段一：归档旧工具正文（Evidence Compaction）
  旧的 ToolResultBlock（工具返回的长文本）存到 SQLite，
  对话历史里只保留一个引用（result_ref）。
  
  LLM 想看详细内容时，用 conversation_fact_lookup 工具按引用回查。

★ 阶段二：LLM 摘要（如果归档后 token 还超阈值）
  如果归档完旧工具正文，对话历史 token 还超阈值，
  再用 LLM 把旧消息摘要成一句话。

★ 触发条件：
  对话历史超过 N 轮时触发（我们用 6 条 = 3 轮）
"""

import os
import json
from openai import OpenAI
from dotenv import load_dotenv
from app.infrastructure.context_evidence import get_evidence_store

load_dotenv()

_client = OpenAI(
    api_key=os.getenv("LLM_API_KEY"),
    base_url=os.getenv("LLM_BASE_URL"),
)

# ★ 配置：对话历史超过多少条时触发压缩
MAX_MESSAGES_BEFORE_COMPRESS = 6  # 保留最近 3 轮（user + assistant 各算一条）

# ★ 配置：工具正文超过多少字时归档
TOOL_RESULT_ARCHIVE_THRESHOLD = 200  # 超过 200 字的工具正文归档到外部存储


def compress_history(messages: list[dict], buyer_id: str = "default-user", session_id: str = "default") -> list[dict]:
    """
    两阶段压缩（生产级设计）。

    :param messages: 完整对话历史（[{role, content}, ...]）
    :param buyer_id: 用户 ID（用于证据存储的作用域）
    :param session_id: 会话 ID（用于证据存储的作用域）
    :return: 压缩后的对话历史
    """
    # ① 如果对话历史没超过阈值，直接返回
    if len(messages) <= MAX_MESSAGES_BEFORE_COMPRESS:
        return messages

    print(f"[context_compaction] 对话历史 {len(messages)} 条，触发两阶段压缩...")

    # ② 分离旧消息和最近消息
    old_messages = messages[:-MAX_MESSAGES_BEFORE_COMPRESS]
    recent_messages = messages[-MAX_MESSAGES_BEFORE_COMPRESS:]

    # ============================================================
    # 阶段一：归档旧工具正文
    # ============================================================
    evidence_store = get_evidence_store()
    archived_count = 0

    for i, msg in enumerate(old_messages):
        content = msg.get("content", "")
        
        # 如果这条消息是"工具返回的长文本"（超过阈值），归档到 SQLite
        if len(content) > TOOL_RESULT_ARCHIVE_THRESHOLD:
            # 保存到 SQLite
            ref = evidence_store.save(
                buyer=buyer_id,
                session=session_id,
                kind="tool_archive",
                payload={"tool": "unknown", "text": content},
            )

            # 对话历史里只保留引用
            old_messages[i] = {
                "role": msg["role"],
                "content": json.dumps({
                    "result_ref": ref,
                    "historical": True,
                    "notice": "旧工具正文已归档，请用 conversation_fact_lookup 按引用回查",
                }, ensure_ascii=False),
            }
            archived_count += 1

    print(f"[context_compaction] 阶段一：归档 {archived_count} 条旧工具正文到 SQLite")

    # ============================================================
    # 阶段二：LLM 摘要（如果归档后还超阈值）
    # ============================================================
    # 计算归档后的消息长度（简化版：只数字符数）
    total_chars = sum(len(m.get("content", "")) for m in old_messages)
    
    # 如果归档后旧消息还是太长（超过 1000 字），再 LLM 摘要
    if total_chars > 1000:
        old_text = "\n".join([
            f"{'用户' if m['role'] == 'user' else '助手'}：{m['content']}"
            for m in old_messages
        ])

        prompt = f"""你是对话历史摘要专家。把以下旧对话历史压缩成 3-5 句话的摘要。

【旧对话历史】：
{old_text}

【摘要规则】：
1. 只保留关键信息（用户的需求、助手的关键回答）
2. 去掉寒暄、重复、无关的内容
3. 用第三人称描述（"用户之前说过 X，助手回答了 Y"）

【摘要】："""

        try:
            response = _client.chat.completions.create(
                model=os.getenv("LLM_MODEL", "qwen-max"),
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3,
                max_tokens=200,
            )
            summary = response.choices[0].message.content.strip()

            print(f"[context_compaction] 阶段二：LLM 摘要完成（{total_chars} 字 → {len(summary)} 字）")

            # 返回：摘要消息 + 最近消息
            summary_message = {
                "role": "user",
                "content": f"【对话历史摘要】{summary}"
            }
            return [summary_message] + recent_messages

        except Exception as e:
            print(f"[context_compaction] 阶段二失败，返回归档后的历史: {e}")

    # 阶段二没触发（归档后够短）
    return old_messages + recent_messages
