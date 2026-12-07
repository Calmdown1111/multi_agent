# -*- coding: utf-8 -*-
"""
harness_metrics —— 评测统计指标（生产级设计 的 scripts/eval/harness/metrics.py）

★ 标准检索指标：
  - Recall@K：期望商品有多少在 top-K 召回里
  - Precision@K：top-K 召回里有多少是期望商品
  - MRR：第一个期望商品排在第几名（1/排名）
  - NDCG@K：排序质量（考虑位置权重，DCG / IDCG）

★ 进阶统计：
  - paired_compare：配对差值 + Bootstrap 95% 置信区间
  - percentile：P95 延迟等
  - 缺失值不补零（重要！失败样本不能被平均掉）

★ 面试能讲：
  为什么需要 Bootstrap CI？
    因为只有 30 个场景，直接算均值不知道"差异是否显著"。
    Bootstrap 4000 次重采样，算 95% 置信区间；如果区间下限 > 0，
    才能说"新版本真的更好"。
"""
from __future__ import annotations

import math
import random
from collections import defaultdict
from statistics import mean
from typing import Any


# ============================================================
# 基础指标（每个 case 的单次得分）
# ============================================================

def recall_at_k(actual: list[str], expected: list[str], k: int) -> float:
    """Recall@K：期望商品有多少在 top-K 召回里。

    例子：actual=[A,B,C,D], expected=[A,E], k=3 → 1/2=0.5（A 在，E 不在）
    """
    top_k = actual[:k]
    if not expected:
        return 0.0
    hits = sum(1 for e in expected if e in top_k)
    return hits / len(expected)


def precision_at_k(actual: list[str], expected: list[str], k: int) -> float:
    """Precision@K：top-K 召回里有多少是期望商品。"""
    top_k = actual[:k]
    if k == 0:
        return 0.0
    hits = sum(1 for a in top_k if a in expected)
    return hits / k


def mrr(actual: list[str], expected: list[str]) -> float:
    """MRR：第一个期望商品排在第几名（1/排名）。

    例子：actual=[X,A,B], expected=[A,E] → 1/2=0.5（A 排第 2）
    """
    for i, a in enumerate(actual, 1):
        if a in expected:
            return 1.0 / i
    return 0.0


def ndcg_at_k(actual: list[str], expected: list[str], k: int) -> float:
    """NDCG@K：归一化折损累计增益（考虑位置权重）。

    DCG = sum( rel_i / log2(i+1) )，位置越靠前权重越高
    IDCG = 理想排序的 DCG（期望商品全在最前）
    NDCG = DCG / IDCG ∈ [0, 1]
    """
    top_k = actual[:k]
    dcg = 0.0
    for i, a in enumerate(top_k, 1):
        if a in expected:
            dcg += 1.0 / math.log2(i + 1)

    # 理想排序：期望商品全在前
    idcg = 0.0
    ideal_count = min(len(expected), k)
    for i in range(ideal_count):
        idcg += 1.0 / math.log2(i + 2)

    return dcg / idcg if idcg > 0 else 0.0


# ============================================================
# 聚合统计
# ============================================================

def percentile(values: list[float], ratio: float = 0.95) -> float | None:
    """百分位数（P95 等）。

    缺失值（None/NaN）自动剔除，不补零。
    """
    valid = sorted(
        v for v in values
        if isinstance(v, (int, float)) and math.isfinite(v)
    )
    if not valid:
        return None
    return valid[max(0, math.ceil(len(valid) * ratio) - 1)]


def aggregate(rows: list[dict], field: str) -> dict:
    """聚合某个字段的总和/已知数/未知数。

    生产级设计 的 metrics.py:total()——关键是缺失值不补零。
    """
    values = []
    for row in rows:
        v = row.get(field)
        values.append(v)

    known = [v for v in values if isinstance(v, (int, float)) and math.isfinite(v) and v >= 0]
    return {
        "total": sum(known) if values and len(known) == len(values) else None,
        "observed_sum": sum(known) if known else None,
        "known": len(known),
        "unknown": len(values) - len(known),
    }


# ============================================================
# 配对差值 + Bootstrap 置信区间
# ============================================================

def paired_compare(
    rows: list[dict],
    baseline: str,
    candidate: str,
    repetitions: int,
    field: str | None = None,
    seed: int = 20261206,
    bootstrap_samples: int = 4000,
) -> dict:
    """配对差值 + Bootstrap 95% 置信区间。

    生产级设计 的 metrics.py:paired()

    参数：
      - rows: 所有评测行，每行有 case_id/strategy/repetition + 指标
      - baseline: 基线策略名（如 'current'）
      - candidate: 候选策略名（如 'vector_only'）
      - repetitions: 每个场景重复次数
      - field: 比较的字段；None 表示比较 passed（成功率）

    返回：
      {
        'scenarios': N,          # 完整配对的场景数
        'estimate': 0.12,        # 平均差值（候选-基线）
        'ci95': [0.05, 0.20],   # 95% 置信区间
      }
    """
    # 按 (case_id, strategy) 分组
    grouped: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        grouped[row["case_id"]][row["strategy"]].append(row)

    pairs = []
    for case_id, strategies in grouped.items():
        a = strategies.get(baseline, [])
        b = strategies.get(candidate, [])
        # 必须完整配对（重复次数一致）
        if any(
            len(g) != repetitions or {r["repetition"] for r in g} != set(range(repetitions))
            for g in (a, b)
        ):
            continue

        # 每个策略多次重复，取均值
        if field is None:
            values_a = [int(r["passed"]) for r in a]
            values_b = [int(r["passed"]) for r in b]
        else:
            values_a = [r.get(field) for r in a]
            values_b = [r.get(field) for r in b]

        # 缺失值剔除（不补零）
        if any(v is None for v in values_a + values_b):
            continue

        pairs.append((mean(values_a), mean(values_b)))

    if not pairs:
        return {"unit": "scenario", "scenarios": 0, "estimate": None, "ci95": None}

    # 统计量：候选 - 基线
    def statistic(points):
        return mean(b - a for a, b in points)

    estimate = statistic(pairs)
    if len(pairs) < 2:
        # 单场景无法估计变异
        return {
            "unit": "scenario",
            "scenarios": len(pairs),
            "estimate": estimate,
            "ci95": None,
        }

    # Bootstrap 重采样
    rng = random.Random(seed)
    samples = [
        statistic(rng.choices(pairs, k=len(pairs)))
        for _ in range(bootstrap_samples)
    ]
    samples = [s for s in samples if s is not None]

    return {
        "unit": "scenario",
        "scenarios": len(pairs),
        "estimate": estimate,
        "ci95": [percentile(samples, 0.025), percentile(samples, 0.975)],
    }


# ============================================================
# 策略汇总
# ============================================================

def summarize_strategy(rows: list[dict], strategy: str) -> dict:
    """汇总某个策略的所有指标。"""
    group = [r for r in rows if r["strategy"] == strategy]
    if not group:
        return {"runs": 0, "success_rate": None}

    # 各场景的指标取均值
    recalls = [r.get("recall@3", 0.0) for r in group]
    hits = [r.get("hit@3", 0.0) for r in group]
    precisions = [r.get("precision@3", 0.0) for r in group]
    mrrs = [r.get("mrr", 0.0) for r in group]
    ndcgs = [r.get("ndcg@3", 0.0) for r in group]
    passed_count = sum(1 for r in group if r.get("passed"))
    elapsed = [r.get("elapsed_ms", 0) for r in group if r.get("elapsed_ms")]

    return {
        "runs": len(group),
        "passed": passed_count,
        "success_rate": passed_count / len(group),
        "hit@3": mean(hits) if hits else None,
        "recall@3": mean(recalls) if recalls else None,
        "precision@3": mean(precisions) if precisions else None,
        "mrr": mean(mrrs) if mrrs else None,
        "ndcg@3": mean(ndcgs) if ndcgs else None,
        "scenario_p95_ms": percentile(elapsed, 0.95),
        # ★ 效率指标（生产级设计 的 usage 汇总）
        "total_input_tokens": sum(r.get("token_usage", {}).get("input_tokens", 0) for r in group),
        "total_output_tokens": sum(r.get("token_usage", {}).get("output_tokens", 0) for r in group),
        "total_tokens": sum(r.get("token_usage", {}).get("total_tokens", 0) for r in group),
        "total_cache_read_tokens": sum(r.get("token_usage", {}).get("cache_read_tokens", 0) for r in group),
        "avg_rewrite_ms": mean([r.get("step_timings", {}).get("rewrite_ms", 0) for r in group]),
        "avg_vector_ms": mean([r.get("step_timings", {}).get("vector_ms", 0) for r in group]),
        "avg_bm25_ms": mean([r.get("step_timings", {}).get("bm25_ms", 0) for r in group]),
        "avg_rerank_ms": mean([r.get("step_timings", {}).get("rerank_ms", 0) for r in group]),
        "failure_cases": [
            r["case_id"] for r in group if not r.get("passed")
        ],
    }
