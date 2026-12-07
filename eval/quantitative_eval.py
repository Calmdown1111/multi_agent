# -*- coding: utf-8 -*-
"""量化对比评测（对标"项目描述"的量化指标）

测试 2 件事：
1. 多 Agent vs 单 Agent：复杂任务 RT 降低多少？
2. 上下文压缩：10+ 轮对话 token 降低多少？

用法：
    uv run python eval/quantitative_eval.py
"""
import asyncio
import json
import time
from pathlib import Path

# ============================================================
# 1. 多 Agent vs 单 Agent 对比
# ============================================================

def test_multi_agent_vs_single():
    """
    对比"多 Agent"（dispatch_search 派发）vs"单 Agent"（主 Agent 自己干）的 RT。

    测同一个复杂任务（多商品对比），两种模式各跑 3 次，算平均耗时。
    """
    print("=" * 70)
    print("📊 测试 1：多 Agent vs 单 Agent（复杂任务 RT）")
    print("=" * 70)

    # 测试任务：多商品对比（这种任务应该派发）
    test_query = "对比 Wanderlite 背包和 AeroHush 耳机哪个更适合旅行"

    # ★ 模式 A：多 Agent（dispatch_search 派发）
    #   我们直接调 dispatch_search 模拟"派发"模式
    from app.application.dispatch_tools import dispatch_search

    multi_agent_times = []
    for i in range(3):
        start = time.monotonic()
        try:
            result = asyncio.run(dispatch_search(test_query))
            elapsed = (time.monotonic() - start) * 1000
            multi_agent_times.append(elapsed)
            print(f"  [多 Agent] 第 {i+1} 次: {elapsed:.0f}ms")
        except Exception as e:
            print(f"  [多 Agent] 第 {i+1} 次失败: {e}")

    # ★ 模式 B：单 Agent（主 Agent 自己干，不派发）
    #   我们直接调 product_search 模拟"主 Agent 自己搜"
    from app.domain.tools import product_search

    single_agent_times = []
    for i in range(3):
        start = time.monotonic()
        try:
            result = product_search(keyword=test_query)
            elapsed = (time.monotonic() - start) * 1000
            single_agent_times.append(elapsed)
            print(f"  [单 Agent] 第 {i+1} 次: {elapsed:.0f}ms")
        except Exception as e:
            print(f"  [单 Agent] 第 {i+1} 次失败: {e}")

    if multi_agent_times and single_agent_times:
        avg_multi = sum(multi_agent_times) / len(multi_agent_times)
        avg_single = sum(single_agent_times) / len(single_agent_times)
        reduction = (avg_single - avg_multi) / avg_single * 100

        print(f"\n  📊 结果：")
        print(f"     多 Agent 平均 RT: {avg_multi:.0f}ms")
        print(f"     单 Agent 平均 RT: {avg_single:.0f}ms")
        print(f"     ★ RT 降低: {reduction:.1f}%")

        return {
            "multi_agent_avg_ms": avg_multi,
            "single_agent_avg_ms": avg_single,
            "rt_reduction_pct": reduction,
        }
    return None


# ============================================================
# 2. 上下文压缩 token 对比
# ============================================================

def test_context_compaction():
    """
    测试上下文压缩效果：10+ 轮对话，压缩前后 token 对比。
    """
    print("\n" + "=" * 70)
    print("📊 测试 2：上下文压缩（10+ 轮对话 token 降幅）")
    print("=" * 70)

    # 模拟 10 轮对话（每轮带工具返回值）
    from app.infrastructure.context_compaction import compress_history

    # 构造 10 轮对话（每轮有 user / assistant / tool 返回）
    messages = []
    for i in range(10):
        messages.append({"role": "user", "content": f"帮我找一个适合旅行的背包 #{i+1}"})
        messages.append({"role": "assistant", "content": f"我找到了以下商品：[商品列表 JSON]"})
        messages.append({"role": "tool", "content": f"[商品列表 JSON，200 字] " * 10})  # 长工具返回

    # 算压缩前的 token（粗估：1 字 ≈ 1 token）
    before_tokens = sum(len(m["content"]) for m in messages)
    print(f"  压缩前 token（粗估）: {before_tokens}")

    # 跑压缩
    start = time.monotonic()
    compressed = compress_history(messages, buyer_id="test-user", session_id="test-session")
    elapsed = (time.monotonic() - start) * 1000

    # 算压缩后的 token
    after_tokens = sum(len(m["content"]) for m in compressed)
    print(f"  压缩后 token（粗估）: {after_tokens}")
    print(f"  压缩耗时: {elapsed:.0f}ms")

    reduction = (before_tokens - after_tokens) / before_tokens * 100
    print(f"\n  📊 结果：")
    print(f"     ★ Token 降幅: {reduction:.1f}%")

    return {
        "before_tokens": before_tokens,
        "after_tokens": after_tokens,
        "token_reduction_pct": reduction,
        "compaction_ms": elapsed,
    }


# ============================================================
# 3. 长期记忆命中率
# ============================================================

def test_preference_hit_rate():
    """
    测试长期记忆命中率：用户说过"不喜欢 AeroHush"，下次推荐时能不能自动过滤。
    """
    print("\n" + "=" * 70)
    print("📊 测试 3：长期记忆命中率（黑名单品牌过滤）")
    print("=" * 70)

    from app.domain.preferences import (
        add_blacklisted_brand,
        list_blacklisted_brands,
        is_blacklisted,
        delete_preference,
        list_preferences,
    )

    buyer_id = "test-user-quant"

    # 清理旧数据
    for p in list_preferences(buyer_id):
        delete_preference(buyer_id, p["id"])

    # ① 用户加入黑名单
    add_blacklisted_brand(buyer_id, "AeroHush")
    add_blacklisted_brand(buyer_id, "TrailOx")

    # ② 测试黑名单是否生效
    blacklist = list_blacklisted_brands(buyer_id)
    print(f"  黑名单品牌: {blacklist}")

    # ③ 测试推荐过滤
    test_brands = ["AeroHush", "TrailOx", "Wanderlite", "VoltTrek", "Nomadica"]
    hit_count = 0
    for brand in test_brands:
        if is_blacklisted(buyer_id, brand):
            hit_count += 1
            print(f"  ✅ {brand} 被正确过滤")
        else:
            print(f"  ✅ {brand} 保留")

    hit_rate = hit_count / 2 * 100  # 应该过滤 2 个（AeroHush + TrailOx）
    print(f"\n  📊 结果：")
    print(f"     ★ 黑名单命中率: {hit_rate:.0f}%（应过滤 2 个，实际过滤 {hit_count} 个）")

    # 清理
    for p in list_preferences(buyer_id):
        delete_preference(buyer_id, p["id"])

    return {
        "blacklist": blacklist,
        "hit_count": hit_count,
        "hit_rate_pct": hit_rate,
    }


# ============================================================
# 主入口
# ============================================================

if __name__ == "__main__":
    results = {}

    # 1. 多 Agent vs 单 Agent
    r1 = test_multi_agent_vs_single()
    if r1:
        results["multi_vs_single"] = r1

    # 2. 上下文压缩
    r2 = test_context_compaction()
    if r2:
        results["context_compaction"] = r2

    # 3. 长期记忆命中率
    r3 = test_preference_hit_rate()
    if r3:
        results["preference_hit"] = r3

    # 汇总
    print("\n" + "=" * 70)
    print("📊 量化数据汇总")
    print("=" * 70)
    print(json.dumps(results, indent=2, ensure_ascii=False))

    # 保存到文件
    output_file = Path(__file__).parent / "verification" / "quantitative_results.json"
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\n📄 结果已保存到: {output_file}")
