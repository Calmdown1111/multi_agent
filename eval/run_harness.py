# -*- coding: utf-8 -*-
"""
run_harness —— 完整评测入口（生产级设计 的 scripts/eval/harness/__main__.py + runner.py）

★ 用法：
  # 1. 快速冒烟（6 个场景 × 1 次）
  uv run python eval/run_harness.py run --profile smoke

  # 2. 开发调参（16 个场景 × 2 次）
  uv run python eval/run_harness.py run --profile dev

  # 3. 留出验收（30 个场景 × 3 次）
  uv run python eval/run_harness.py run --profile release --require-benefit

  # 4. 验证已有报告（检查源码指纹）
  uv run python eval/run_harness.py verify eval/verification/harness-xxx

  # 5. 诊断单个场景
  uv run python eval/run_harness.py run --case recall-exact-pid --skip-contracts

★ 完整设计（生产级设计，面试能讲）：
  ┌────────────────────────────────────────────────────────┐
  │ 1. 每次跑用新目录                                       │
  │    eval/verification/harness-YYYYMMDD-HHMMSS/          │
  │    → 保留历史证据，不覆盖旧报告                            │
  │                                                        │
  │ 2. 源码归档 source.tar.gz（防作弊）                       │
  │    → 防止"评测完后又改代码"                              │
  │                                                        │
  │ 3. 单行 JSONL 落盘（rows/xxx.json + attempts.jsonl）    │
  │    → 随时可中断续跑                                      │
  │                                                        │
  │ 4. active.json（当前在跑哪个 case）                       │
  │    → 杀掉后知道跑到哪了                                   │
  │                                                        │
  │ 5. contracts 离线契约（不调 LLM）                         │
  │    → 每次提交都跑，30 秒完成                              │
  │                                                        │
  │ 6. 用 seed 打乱 case 顺序                                │
  │    → 防顺序偏差                                         │
  │                                                        │
  │ 7. Bootstrap 4000 次重采样算 95% CI                     │
  │    → 统计严谨，不说"平均降了"这种话                        │
  │                                                        │
  │ 8. 缺失值不补零                                         │
  │    → 失败样本不能被平均掉                                 │
  │                                                        │
  │ 9. min_interval_seconds（网关节流）                     │
  │    → 避免被百炼限流                                      │
  └────────────────────────────────────────────────────────┘
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import random
import sys
import tarfile
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

# 把项目根目录加到 Python 路径
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from eval.harness_metrics import (
    recall_at_k,
    precision_at_k,
    mrr,
    ndcg_at_k,
    paired_compare,
    summarize_strategy,
)
from eval.harness_report import render as render_report


# ============================================================
# 加载 suite 和 cases
# ============================================================

def load_suite() -> dict:
    """加载 eval/suite.json + eval/cases.json。"""
    eval_dir = Path(__file__).parent

    with open(eval_dir / "suite.json", "r", encoding="utf-8") as f:
        suite = json.load(f)

    with open(eval_dir / "cases.json", "r", encoding="utf-8") as f:
        cases = json.load(f)

    suite["_cases"] = cases
    suite["_case_by_id"] = {c["id"]: c for c in cases}

    # 计算数据集的 sha256（防数据集被改）
    suite["_dataset_sha256"] = hashlib.sha256(
        json.dumps(cases, ensure_ascii=False, sort_keys=True).encode()
    ).hexdigest()
    suite["_suite_sha256"] = hashlib.sha256(
        json.dumps({k: v for k, v in suite.items() if not k.startswith("_")},
                   ensure_ascii=False, sort_keys=True).encode()
    ).hexdigest()

    return suite


# ============================================================
# 源码归档（防作弊）—— 生产级设计 的 contracts.py:source_manifest()
# ============================================================

# 要归档的源码目录（不含 .env / 数据库 / __pycache__）
_SOURCE_GLOBS = [
    "app/**/*.py",
    "eval/harness_metrics.py",
    "eval/harness_report.py",
    "eval/run_harness.py",
]


def source_fingerprint() -> dict:
    """计算当前源码的 sha256 指纹。

    生产级设计：如果跑完后源码变了，verify 会失败，必须重跑。
    """
    h = hashlib.sha256()
    files = []
    for pattern in _SOURCE_GLOBS:
        for f in ROOT.glob(pattern):
            if "__pycache__" in str(f):
                continue
            try:
                rel = f.relative_to(ROOT).as_posix()
                h.update(rel.encode())
                h.update(b"\0")
                h.update(f.read_bytes())
                h.update(b"\0")
                files.append(rel)
            except OSError:
                pass
    files.sort()
    return {
        "sha256": h.hexdigest(),
        "files": files,
        "file_count": len(files),
    }


def archive_source(output_dir: Path) -> str:
    """把源码打包成 source.tar.gz 到输出目录。

    生产级设计：归档白名单源码，绝不打包 .env/数据库。
    """
    archive_path = output_dir / "source.tar.gz"
    with tarfile.open(archive_path, "w:gz") as archive:
        for pattern in _SOURCE_GLOBS:
            for f in ROOT.glob(pattern):
                if "__pycache__" in str(f):
                    continue
                try:
                    arcname = f.relative_to(ROOT).as_posix()
                    archive.add(f, arcname=arcname, recursive=False)
                except OSError:
                    pass
    return hashlib.sha256(archive_path.read_bytes()).hexdigest()


# ============================================================
# Contracts 离线契约测试（不调 LLM）
# ============================================================

def run_contracts(suite: dict) -> dict:
    """跑离线契约测试（不调 LLM，纯函数校验）。

    生产级设计：contracts profile 不调 LLM，只跑 pytest 安全契约。
    我们简化为：
      1. cases.json 结构合法
      2. suite.json 配置完整
      3. 每个 case 的 expected_any 里的商品 ID 都真实存在
      4. 策略配置合法
    """
    start = time.monotonic()
    failures: list[str] = []
    checks = 0

    # 1. cases 结构合法
    for case in suite["_cases"]:
        checks += 1
        required_fields = ["id", "query", "title"]
        for field in required_fields:
            if field not in case:
                failures.append(f"case {case.get('id', '?')} 缺少字段 {field}")

    # 2. 期望商品 ID 真实存在
    from app.domain.catalog import PRODUCT_BY_ID
    all_brands = {p.get("brand") for p in PRODUCT_BY_ID.values()}
    for case in suite["_cases"]:
        expected = case.get("expected_any", []) + case.get("expected_only", [])
        for pid in expected:
            checks += 1
            if pid not in PRODUCT_BY_ID:
                failures.append(f"case {case['id']} 的期望商品 {pid} 不存在于目录")

        # 期望品牌真实存在
        for brand in case.get("expected_brands", []):
            checks += 1
            if brand not in all_brands:
                failures.append(f"case {case['id']} 的期望品牌 {brand} 不存在于目录")

    # 3. suite profiles 引用的 case 都存在
    for profile_name, profile_conf in suite["profiles"].items():
        for cid in profile_conf.get("cases", []):
            checks += 1
            if cid not in suite["_case_by_id"]:
                failures.append(f"profile {profile_name} 引用了不存在的 case {cid}")

    # 4. 策略配置合法
    for strat_name, strat_conf in suite["strategies"].items():
        checks += 1
        if "overrides" not in strat_conf:
            failures.append(f"策略 {strat_name} 缺少 overrides")

    elapsed_ms = (time.monotonic() - start) * 1000

    return {
        "passed": len(failures) == 0,
        "checks": checks,
        "failures": failures,
        "elapsed_ms": elapsed_ms,
    }


# ============================================================
# 跑单个 case（核心：执行召回 + 打分）
# ============================================================

def execute_case(case: dict, strategy: str, overrides: dict, runtime: dict) -> dict:
    """执行单个评测场景。

    返回一行结果（dict），包含 case_id / strategy / repetition / 指标 / passed 等。
    """
    from app.infrastructure.vector_store import search_products_by_vector
    from app.infrastructure.bm25_store import search_products_by_bm25
    from app.infrastructure.query_rewrite import rewrite_query_with_usage, set_current_chat_history
    from app.infrastructure.rerank import rerank_products

    query = case["query"]
    set_current_chat_history([])  # 评测时没有多轮上下文

    top_k_recall = runtime.get("top_k_recall", 5)
    top_k_rerank = runtime.get("top_k_rerank", 3)

    # ★ 分步耗时统计（生产级设计 的 usage 记录）
    step_timings = {
        "rewrite_ms": 0.0,
        "vector_ms": 0.0,
        "bm25_ms": 0.0,
        "rerank_ms": 0.0,
    }
    token_usage = {
        "input_tokens": 0,
        "output_tokens": 0,
        "total_tokens": 0,
        "cache_read_tokens": 0,
    }

    start = time.monotonic()
    error = None
    actual_ids: list[str] = []

    try:
        # ① 查询改写（可选）—— 用带 usage 的版本
        import re
        is_product_id = bool(re.match(r"^P\d+$", query.strip()))
        rewritten = query
        if overrides.get("use_query_rewrite", True) and not is_product_id:
            rewrite_start = time.monotonic()
            try:
                # ★ 根据策略决定是否开启缓存和技能注入
                enable_cache = overrides.get("enable_prompt_cache", False)
                inject_skills = overrides.get("inject_skill_catalog", False)
                rewrite_result = rewrite_query_with_usage(
                    query,
                    enable_cache=enable_cache,
                    inject_skills=inject_skills,
                )
                rewritten = rewrite_result["rewritten"]
                step_timings["rewrite_ms"] = rewrite_result["elapsed_ms"]
                token_usage["input_tokens"] = rewrite_result["input_tokens"]
                token_usage["output_tokens"] = rewrite_result["output_tokens"]
                token_usage["total_tokens"] = rewrite_result["total_tokens"]
                token_usage["cache_read_tokens"] = rewrite_result.get("cache_read_tokens", 0)
            except Exception as e:
                error = f"rewrite_failed: {type(e).__name__}"
                rewritten = query
                step_timings["rewrite_ms"] = (time.monotonic() - rewrite_start) * 1000
        else:
            step_timings["rewrite_ms"] = 0.0  # 跳过改写，耗时 0

        # ② 向量召回（可选）
        vector_start = time.monotonic()
        vector_results = []
        if overrides.get("use_vector", True):
            vector_results = search_products_by_vector(rewritten, top_k=top_k_recall, min_score=0.3)
        step_timings["vector_ms"] = (time.monotonic() - vector_start) * 1000

        # ③ BM25 召回（可选）
        bm25_start = time.monotonic()
        bm25_results = []
        if overrides.get("use_bm25", True):
            bm25_results = search_products_by_bm25(query, top_k=top_k_recall)
        step_timings["bm25_ms"] = (time.monotonic() - bm25_start) * 1000

        # ④ 混合去重
        hybrid = []
        seen = set()
        for p in vector_results + bm25_results:
            if p["id"] not in seen:
                hybrid.append(p)
                seen.add(p["id"])
        hybrid = hybrid[:top_k_recall]

        # ⑤ Rerank（可选）
        rerank_start = time.monotonic()
        if overrides.get("use_rerank", True) and hybrid:
            reranked = rerank_products(query, hybrid, top_k=top_k_rerank)
            actual_ids = [p["id"] for p in reranked]
        else:
            actual_ids = [p["id"] for p in hybrid[:top_k_rerank]]
        step_timings["rerank_ms"] = (time.monotonic() - rerank_start) * 1000

    except Exception as e:
        error = f"{type(e).__name__}: {str(e)[:100]}"
        actual_ids = []

    elapsed_ms = (time.monotonic() - start) * 1000

    # ⑥ 计算指标
    from app.domain.catalog import PRODUCT_BY_ID

    # 解析期望品牌 → 期望商品 ID 集合
    expected_brands = case.get("expected_brands", [])
    forbidden_brands = case.get("forbidden_brands", [])

    expected = list({
        pid for pid, p in PRODUCT_BY_ID.items()
        if p.get("brand") in expected_brands
    })

    # 如果有 expected_only（精确匹配）
    if "expected_only" in case:
        expected = case["expected_only"]

    # 如果有 expected_top1（top-1 必须是这个 ID），把它也加入 expected
    expected_top1 = case.get("expected_top1")
    if expected_top1:
        expected = list(set(expected) | {expected_top1})

    recall = recall_at_k(actual_ids, expected, k=top_k_rerank)
    precision = precision_at_k(actual_ids, expected, k=top_k_rerank)
    mrr_score = mrr(actual_ids, expected)
    ndcg = ndcg_at_k(actual_ids, expected, k=top_k_rerank)

    # ⑦ ★ hit@3 判定（多约束）
    # A. 期望命中：top-3 里有任意一个期望品牌商品
    hit_at_k = 1.0 if any(a in expected for a in actual_ids) else 0.0

    # B. 禁止品牌：top-3 里不能出现 forbidden_brands 的商品
    forbidden_hits = [
        a for a in actual_ids
        if PRODUCT_BY_ID.get(a, {}).get("brand") in forbidden_brands
    ]

    # C. top-1 精确匹配（如果有 expected_top1）
    top1_match = 1.0 if (expected_top1 and actual_ids and actual_ids[0] == expected_top1) else 0.0

    # 综合判定：必须 A 命中 + B 不出现禁止品牌 + C（如果要求）top-1 匹配
    passed = (
        error is None
        and hit_at_k > 0
        and len(forbidden_hits) == 0
        and (expected_top1 is None or top1_match > 0)
    )

    return {
        "case_id": case["id"],
        "strategy": strategy,
        "repetition": 0,  # 由外层填
        "query": query,
        "expected": expected,
        "actual": actual_ids,
        "recall@3": recall,
        "hit@3": hit_at_k,
        "forbidden_hits": forbidden_hits,
        "top1_match": top1_match,
        "expected_top1": expected_top1,
        "precision@3": precision,
        "mrr": mrr_score,
        "ndcg@3": ndcg,
        "passed": passed,
        "error": error,
        "elapsed_ms": elapsed_ms,
        "step_timings": step_timings,
        "token_usage": token_usage,
        "critical": case.get("critical", False),
        "title": case.get("title", ""),
        "kind": case.get("kind", ""),
    }


# ============================================================
# 主流程：跑 profile
# ============================================================

def run_profile(
    profile: str,
    output_dir: Path,
    *,
    strategies: list[str] | None = None,
    case_ids: list[str] | None = None,
    skip_contracts: bool = False,
    require_benefit: bool = False,
) -> dict:
    """跑一个完整 profile 的评测。"""
    suite = load_suite()
    if profile not in suite["profiles"]:
        raise ValueError(f"未知 profile: {profile}")

    profile_conf = suite["profiles"][profile]
    names = strategies or ["current", "vector_only"]
    if "current" not in names:
        raise ValueError("策略必须包含 current（基线）")

    ids = case_ids or profile_conf["cases"]
    unknown = set(ids) - set(suite["_case_by_id"].keys())
    if unknown:
        raise ValueError(f"未知 case: {unknown}")

    # 诊断模式：手动选场景不算完整评测
    actual_profile = "diagnostic" if case_ids or skip_contracts else profile

    # 创建输出目录
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "rows").mkdir(exist_ok=True)

    # ① 冻结源码指纹
    frozen = source_fingerprint()

    # ② 归档源码 tar.gz（防作弊）
    archive_sha = archive_source(output_dir)

    # 构建 manifest
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
    manifest = {
        "schema_version": suite["schema_version"],
        "run_id": run_id,
        "status": "running",
        "profile": actual_profile,
        "requested_profile": profile,
        "cases": ids,
        "strategies": names,
        "repetitions": profile_conf["repetitions"],
        "model": os.getenv("LLM_MODEL", "unknown"),
        "dataset_version": suite["dataset_version"],
        "dataset_provenance": suite["dataset_provenance"],
        "dataset_sha256": suite["_dataset_sha256"],
        "suite_sha256": suite["_suite_sha256"],
        "runtime": suite["runtime"],
        "gates": suite["gates"],
        "limits": suite["limits"],
        "source": frozen,
        "source_archive_sha256": archive_sha,
        "source_stable": None,
        "policy_overrides": {n: suite["strategies"][n]["overrides"] for n in names},
        "scorer_version": suite["scorer_version"],
        "started_at": datetime.now(timezone.utc).isoformat(),
        "contracts": None,
    }

    # 保存初始文件
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (output_dir / "cases.json").write_text(
        json.dumps([suite["_case_by_id"][c] for c in ids], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (output_dir / "suite.json").write_text(
        json.dumps({k: v for k, v in suite.items() if not k.startswith("_")},
                   ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    # 单行 JSONL：所有调用的账本（生产级设计 的 attempts.jsonl）
    attempts_file = (output_dir / "attempts.jsonl").open("a", encoding="utf-8")

    print(f"\n{'='*70}")
    print(f"🚀 Harness 评测开始")
    print(f"   Profile: {actual_profile}（请求: {profile}）")
    print(f"   场景数: {len(ids)} × 策略 {names} × 重复 {profile_conf['repetitions']}")
    print(f"   输出目录: {output_dir}")
    print(f"   源码指纹: {frozen['sha256'][:16]}...（{frozen['file_count']} 个文件）")
    print(f"{'='*70}\n")

    # ③ 跑 contracts 离线契约（不调 LLM）
    if not skip_contracts:
        print("📋 跑离线契约测试...")
        contract_result = run_contracts(suite)
        manifest["contracts"] = contract_result
        (output_dir / "contracts.json").write_text(
            json.dumps(contract_result, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        if not contract_result["passed"]:
            manifest["status"] = "failed"
            manifest["error"] = "contract_checks_failed"
            print(f"❌ 契约测试失败（{len(contract_result['failures'])} 个）:")
            for f in contract_result["failures"][:5]:
                print(f"   - {f}")
            (output_dir / "manifest.json").write_text(
                json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            attempts_file.close()
            return {"matrix_complete": False, "failure_count": 1, "gates": {}, "report": str(output_dir / "report.html")}
        print(f"✅ 契约测试通过（{contract_result['checks']} 项，{contract_result['elapsed_ms']:.0f}ms）\n")

    rows: list[dict] = []
    seed = suite["runtime"]["seed"]
    min_interval = suite["runtime"].get("min_interval_seconds", 1)
    order = list(ids)
    random.Random(seed).shuffle(order)
    last_call_ts = 0.0

    try:
        for rep in range(profile_conf["repetitions"]):
            for case_id in order:
                case = suite["_case_by_id"][case_id]
                # 轮换策略顺序（避免策略顺序偏差）
                rotated = names[rep % len(names):] + names[:rep % len(names)]
                for strategy in rotated:
                    overrides = suite["strategies"][strategy]["overrides"]

                    # ④ active.json：当前在跑哪个 case（生产级设计）
                    identity = {"case_id": case_id, "strategy": strategy, "repetition": rep}
                    (output_dir / "active.json").write_text(
                        json.dumps(identity, ensure_ascii=False), encoding="utf-8"
                    )

                    # ⑤ 网关节流（min_interval_seconds）
                    wait = min_interval - (time.monotonic() - last_call_ts)
                    if wait > 0:
                        time.sleep(wait)
                    last_call_ts = time.monotonic()

                    print(f"[{rep+1}/{profile_conf['repetitions']}] {case_id} / {strategy} ...", end=" ", flush=True)

                    row = execute_case(case, strategy, overrides, suite["runtime"])
                    row["repetition"] = rep
                    rows.append(row)

                    # ⑥ 落盘单行（rows/xxx.json）
                    row_file = output_dir / "rows" / f"{case_id}-{strategy}-{rep}.json"
                    row_file.write_text(
                        json.dumps(row, ensure_ascii=False, indent=2), encoding="utf-8"
                    )

                    # ⑦ 落盘 attempts.jsonl（单行 JSONL 账本）
                    attempts_file.write(json.dumps({
                        **identity,
                        "recall@3": row["recall@3"],
                        "passed": row["passed"],
                        "elapsed_ms": row["elapsed_ms"],
                        "error": row["error"],
                    }, ensure_ascii=False) + "\n")
                    attempts_file.flush()

                    # 即时输出
                    status = "✅" if row["passed"] else "❌"
                    print(f"{status} hit@3={row['hit@3']:.0f} Recall@3={row['recall@3']:.2f} ({row['elapsed_ms']:.0f}ms)")

        manifest["status"] = "completed"

    except (KeyboardInterrupt, asyncio.CancelledError):
        manifest["status"] = "cancelled"
        raise
    except Exception as e:
        manifest["status"] = "failed"
        manifest["error"] = type(e).__name__
        raise
    finally:
        attempts_file.close()
        # 删除 active.json（表示跑完了）
        (output_dir / "active.json").unlink(missing_ok=True)

        # 检查源码是否被改动
        current = source_fingerprint()
        manifest["source_stable"] = current["sha256"] == frozen["sha256"]
        manifest["finished_at"] = datetime.now(timezone.utc).isoformat()

    # ============================================================
    # 计算汇总指标
    # ============================================================
    print(f"\n{'='*70}")
    print(f"📊 计算汇总指标")
    print(f"{'='*70}\n")

    strategies_summary = {}
    for name in names:
        strategies_summary[name] = summarize_strategy(rows, name)
        s = strategies_summary[name]
        print(f"  {name}:")
        print(f"    成功率: {s['success_rate']:.1%}" if s['success_rate'] is not None else "    成功率: -")
        print(f"    hit@3:  {s['hit@3']:.2f}" if s['hit@3'] is not None else "    hit@3: -")
        print(f"    Recall@3: {s['recall@3']:.3f}" if s['recall@3'] is not None else "    Recall@3: -")
        print(f"    MRR: {s['mrr']:.3f}" if s['mrr'] is not None else "    MRR: -")
        print(f"    NDCG@3: {s['ndcg@3']:.3f}" if s['ndcg@3'] is not None else "    NDCG@3: -")
        # ★ 效率指标
        print(f"    总 token: input={s['total_input_tokens']} output={s['total_output_tokens']} total={s['total_tokens']}")
        if s['total_cache_read_tokens'] > 0:
            print(f"    ★ 缓存命中: {s['total_cache_read_tokens']} token（节省 {s['total_cache_read_tokens']/s['total_input_tokens']*100:.0f}% 输入成本）")
        print(f"    分步耗时: rewrite={s['avg_rewrite_ms']:.0f}ms vector={s['avg_vector_ms']:.0f}ms bm25={s['avg_bm25_ms']:.0f}ms rerank={s['avg_rerank_ms']:.0f}ms")

    # 配对差值（vs current 基线）
    paired_intervals = {}
    baseline = "current"
    for name in names:
        if name == baseline:
            continue
        interval = paired_compare(
            rows, baseline, name, profile_conf["repetitions"],
            field="recall@3", seed=seed,
        )
        paired_intervals[name] = interval
        print(f"\n  vs 基线 ({name} - {baseline}):")
        print(f"    平均差值: {interval['estimate']:+.3f}" if interval['estimate'] is not None else "    平均差值: -")
        if interval['ci95'] and interval['ci95'][0] is not None:
            print(f"    95% CI: [{interval['ci95'][0]:+.3f}, {interval['ci95'][1]:+.3f}]")

    # ============================================================
    # Gates 判定
    # ============================================================
    gates_result = {}
    policy = suite["gates"]
    for name in names:
        if name == baseline:
            continue
        reasons = []
        s = strategies_summary[name]

        # 1. hit@3 门槛（关键指标）
        if s.get("hit@3") is None or s["hit@3"] < policy["hit_at_3_min"]:
            reasons.append(f"hit@3 ({s.get('hit@3', 0):.2f}) < 门槛 {policy['hit_at_3_min']}")

        # 2. MRR 门槛
        if s.get("mrr") is None or s["mrr"] < policy["mrr_min"]:
            reasons.append(f"MRR ({s.get('mrr', 0):.2f}) < 门槛 {policy['mrr_min']}")

        # 3. NDCG 门槛
        if s.get("ndcg@3") is None or s["ndcg@3"] < policy["ndcg_at_3_min"]:
            reasons.append(f"NDCG@3 ({s.get('ndcg@3', 0):.2f}) < 门槛 {policy['ndcg_at_3_min']}")

        critical_fails = [
            r for r in rows
            if r["strategy"] == name and r.get("critical") and not r["passed"]
        ]
        if len(critical_fails) > policy["critical_failures_max"]:
            reasons.append(f"关键场景失败 {len(critical_fails)} 次（上限 {policy['critical_failures_max']}）")

        if policy.get("require_positive_reduction_ci") and name in paired_intervals:
            interval = paired_intervals[name]
            if interval["ci95"] is None or interval["ci95"][0] is None:
                reasons.append("无法计算置信区间（场景数不足）")
            elif interval["ci95"][0] <= 0:
                reasons.append(f"CI 下限 {interval['ci95'][0]:+.3f} ≤ 0，未证明显著优于基线")

        gates_result[name] = {
            "status": "BENEFIT_VERIFIED" if not reasons else "BLOCKED",
            "reasons": reasons,
        }

    # 保存完整 manifest
    manifest["strategies_summary"] = strategies_summary
    manifest["paired_intervals"] = paired_intervals
    manifest["gates_result"] = gates_result
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (output_dir / "results.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # 渲染 HTML 报告
    report_path = render_report(output_dir, manifest, rows)
    print(f"\n📄 HTML 报告: {report_path}")

    # 退出码
    failed = manifest["status"] != "completed" or not manifest["source_stable"]
    failure_count = sum(1 for r in rows if not r["passed"])
    failed = failed or failure_count > 0

    if require_benefit:
        for g in gates_result.values():
            if g["status"] != "BENEFIT_VERIFIED":
                failed = True
                break

    return {
        "matrix_complete": True,
        "failure_count": failure_count,
        "gates": gates_result,
        "report": str(report_path),
    }


# ============================================================
# verify：检查已有报告是否还可信
# ============================================================

def verify_run(path: Path, minimum: str = "smoke") -> dict:
    """验证已有评测目录的证据是否还可信。

    生产级设计 的 __main__.py:verify_run()
    """
    manifest_path = path / "manifest.json"
    if not manifest_path.exists():
        return {"passed": False, "reasons": ["manifest.json 不存在"], "report": str(path)}

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    reasons = []

    # 1. 源码指纹是否还一致
    current = source_fingerprint()
    if manifest["source"]["sha256"] != current["sha256"]:
        reasons.append("评测后源码已改变，必须重跑")

    # 2. 状态是否 completed
    if manifest["status"] != "completed":
        reasons.append(f"运行未完成（状态: {manifest['status']}）")

    # 3. 档位是否满足
    allowed = {"smoke": {"smoke", "dev", "release"}, "release": {"release"}}
    if manifest["profile"] not in allowed.get(minimum, set()):
        reasons.append(f"档位 {manifest['profile']} 不满足最低要求 {minimum}")

    # 4. 契约测试是否通过
    contracts = manifest.get("contracts", {})
    if contracts and not contracts.get("passed"):
        reasons.append("安全契约未通过")

    return {
        "passed": not reasons,
        "reasons": reasons,
        "report": str(path / "report.html"),
    }


# ============================================================
# CLI 入口
# ============================================================

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="跑评测")
    run.add_argument("--profile", choices=["contracts", "smoke", "dev", "release"], default="smoke")
    run.add_argument("--output", type=Path, default=None)
    run.add_argument("--strategies", default="current,vector_only")
    run.add_argument("--case", action="append", help="诊断指定场景")
    run.add_argument("--skip-contracts", action="store_true")
    run.add_argument("--require-benefit", action="store_true", help="Gates 不通过时返回非零")

    verify = sub.add_parser("verify", help="验证已有报告")
    verify.add_argument("directory", type=Path)
    verify.add_argument("--minimum", choices=["smoke", "release"], default="smoke")

    args = parser.parse_args()

    if args.command == "run":
        if args.output is None:
            ts = datetime.now().strftime("%Y%m%d-%H%M%S")
            args.output = Path(__file__).parent / "verification" / f"harness-{ts}"

        try:
            result = run_profile(
                args.profile,
                args.output,
                strategies=args.strategies.split(","),
                case_ids=args.case,
                skip_contracts=args.skip_contracts,
                require_benefit=args.require_benefit,
            )
            print(f"\n✅ 评测完成。失败数: {result['failure_count']}")
            print(f"📄 报告: {result['report']}")
            return 2 if result["failure_count"] > 0 else 0
        except KeyboardInterrupt:
            print("\n评测已中断，已保存的部分结果保留。")
            return 130
        except (ValueError, FileNotFoundError) as e:
            print(f"❌ 错误: {e}")
            return 2

    elif args.command == "verify":
        result = verify_run(args.directory, args.minimum)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result["passed"] else 2


if __name__ == "__main__":
    sys.exit(main())
