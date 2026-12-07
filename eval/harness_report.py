# -*- coding: utf-8 -*-
"""
harness_report —— HTML 评测报告生成（生产级设计 的 scripts/eval/harness/report.py）

★ 报告结构（面试能讲）：
  1. 顶部摘要：run_id / 档位 / 模型 / 源码指纹
  2. 策略对比表：每个策略的 Recall@3 / MRR / NDCG / 成功率
  3. 配对差值 + 95% CI：是否真的优于基线
  4. Gates 判定：通过/不通过 + 原因
  5. 详细 case 表：每个场景的得分
  6. 失败样本：只展示失败的，便于调试
  7. 运行元信息：runtime / gates / limits
"""
from __future__ import annotations

import html
import json
from datetime import datetime, timezone
from pathlib import Path


def render(output_dir: Path, manifest: dict, rows: list[dict]) -> Path:
    """渲染 HTML 报告到 output_dir/report.html。"""
    report_path = output_dir / "report.html"

    # 计算摘要
    strategies_summary = manifest.get("strategies_summary", {})
    gates = manifest.get("gates_result", {})
    paired = manifest.get("paired_intervals", {})

    html_parts = [_HTML_HEAD]
    html_parts.append(_render_header(manifest))
    html_parts.append(_render_strategies_table(strategies_summary))
    html_parts.append(_render_paired_intervals(paired))
    html_parts.append(_render_gates(gates, manifest))
    html_parts.append(_render_rows_table(rows))
    html_parts.append(_render_failures(rows))
    html_parts.append(_render_meta(manifest))
    html_parts.append(_HTML_TAIL)

    report_path.write_text("\n".join(html_parts), encoding="utf-8")
    return report_path


# ============================================================
# 内部渲染函数
# ============================================================

_HTML_HEAD = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<title>Harness 评测报告</title>
<style>
  body { font-family: -apple-system, "Segoe UI", "PingFang SC", sans-serif; margin: 24px; color: #222; background: #fafafa; }
  h1 { color: #1a73e8; border-bottom: 3px solid #1a73e8; padding-bottom: 8px; }
  h2 { color: #333; margin-top: 32px; border-left: 4px solid #1a73e8; padding-left: 10px; }
  .summary { background: #fff; padding: 16px; border-radius: 8px; box-shadow: 0 1px 3px rgba(0,0,0,0.08); margin: 16px 0; }
  .summary-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 12px; }
  .metric { background: #f8f9fa; padding: 10px; border-radius: 6px; }
  .metric .label { color: #666; font-size: 12px; }
  .metric .value { font-size: 20px; font-weight: 600; color: #1a73e8; }
  table { width: 100%; border-collapse: collapse; background: #fff; box-shadow: 0 1px 3px rgba(0,0,0,0.08); }
  th, td { padding: 10px 12px; text-align: left; border-bottom: 1px solid #eee; font-size: 13px; }
  th { background: #f1f3f4; font-weight: 600; color: #333; }
  tr:hover { background: #f8f9fa; }
  .pass { color: #188038; font-weight: 600; }
  .fail { color: #d93025; font-weight: 600; }
  .badge { display: inline-block; padding: 2px 8px; border-radius: 10px; font-size: 11px; font-weight: 600; }
  .badge-pass { background: #e6f4ea; color: #188038; }
  .badge-fail { background: #fce8e6; color: #d93025; }
  .badge-info { background: #e8f0fe; color: #1a73e8; }
  .mono { font-family: "SF Mono", Consolas, monospace; font-size: 12px; }
  .details { font-size: 12px; color: #666; }
  code { background: #f1f3f4; padding: 2px 6px; border-radius: 3px; font-size: 12px; }
</style>
</head>
<body>
"""


_HTML_TAIL = """
</body>
</html>
"""


def _render_header(manifest: dict) -> str:
    status = manifest.get("status", "unknown")
    status_class = "badge-pass" if status == "completed" else "badge-fail"
    return f"""
<h1>📊 Harness 评测报告</h1>
<div class="summary">
  <div class="summary-grid">
    <div class="metric"><div class="label">Run ID</div><div class="value mono">{html.escape(manifest.get('run_id', '-'))}</div></div>
    <div class="metric"><div class="label">档位</div><div class="value">{html.escape(manifest.get('profile', '-'))}</div></div>
    <div class="metric"><div class="label">状态</div><div class="value"><span class="badge {status_class}">{html.escape(status)}</span></div></div>
    <div class="metric"><div class="label">模型</div><div class="value mono">{html.escape(manifest.get('model', '-'))}</div></div>
    <div class="metric"><div class="label">数据集</div><div class="value">{html.escape(manifest.get('dataset_version', '-'))}</div></div>
    <div class="metric"><div class="label">场景数</div><div class="value">{len(manifest.get('cases', []))}</div></div>
    <div class="metric"><div class="label">策略数</div><div class="value">{len(manifest.get('strategies', []))}</div></div>
    <div class="metric"><div class="label">重复次数</div><div class="value">{manifest.get('repetitions', 1)}</div></div>
  </div>
</div>
"""


def _render_strategies_table(summary: dict) -> str:
    if not summary:
        return ""
    rows_html = []
    for name, s in summary.items():
        sr = s.get("success_rate")
        sr_str = f"{sr:.1%}" if sr is not None else "-"
        recall = s.get("recall@3")
        recall_str = f"{recall:.3f}" if recall is not None else "-"
        mrr = s.get("mrr")
        mrr_str = f"{mrr:.3f}" if mrr is not None else "-"
        ndcg = s.get("ndcg@3")
        ndcg_str = f"{ndcg:.3f}" if ndcg is not None else "-"
        p95 = s.get("scenario_p95_ms")
        p95_str = f"{p95:.0f}ms" if p95 is not None else "-"
        rows_html.append(f"""
<tr>
  <td class="mono">{html.escape(name)}</td>
  <td>{s.get('runs', 0)}</td>
  <td class="{'pass' if sr and sr >= 0.8 else 'fail'}">{sr_str}</td>
  <td>{recall_str}</td>
  <td>{mrr_str}</td>
  <td>{ndcg_str}</td>
  <td>{p95_str}</td>
</tr>
""")
    return f"""
<h2>🎯 策略对比</h2>
<table>
  <thead><tr>
    <th>策略</th><th>运行次数</th><th>成功率</th>
    <th>Recall@3</th><th>MRR</th><th>NDCG@3</th><th>P95 延迟</th>
  </tr></thead>
  <tbody>{''.join(rows_html)}</tbody>
</table>
"""


def _render_paired_intervals(paired: dict) -> str:
    if not paired:
        return ""
    rows_html = []
    for name, interval in paired.items():
        est = interval.get("estimate")
        est_str = f"{est:+.3f}" if est is not None else "-"
        ci = interval.get("ci95")
        if ci and ci[0] is not None and ci[1] is not None:
            ci_str = f"[{ci[0]:+.3f}, {ci[1]:+.3f}]"
            # CI 下限 > 0 → 显著优于基线
            significant = "✅ 显著" if ci[0] > 0 else "❌ 不显著"
        else:
            ci_str = "-"
            significant = "-"
        rows_html.append(f"""
<tr>
  <td class="mono">{html.escape(name)}</td>
  <td>{interval.get('scenarios', 0)}</td>
  <td>{est_str}</td>
  <td class="mono">{ci_str}</td>
  <td>{significant}</td>
</tr>
""")
    return f"""
<h2>📊 配对差值 vs 基线（Bootstrap 95% CI）</h2>
<table>
  <thead><tr>
    <th>候选策略</th><th>配对场景数</th><th>平均差值</th><th>95% CI</th><th>显著性</th>
  </tr></thead>
  <tbody>{''.join(rows_html)}</tbody>
</table>
<p class="details">注：CI 下限 > 0 才能说"新版本真的更好"（统计显著）。</p>
"""


def _render_gates(gates: dict, manifest: dict) -> str:
    if not gates:
        return ""
    rows_html = []
    for name, g in gates.items():
        status = g.get("status", "-")
        status_class = "badge-pass" if status == "BENEFIT_VERIFIED" else "badge-fail"
        reasons = g.get("reasons", [])
        reasons_str = "<br>".join(f"• {html.escape(r)}" for r in reasons) if reasons else "✅ 全部通过"
        rows_html.append(f"""
<tr>
  <td class="mono">{html.escape(name)}</td>
  <td><span class="badge {status_class}">{html.escape(status)}</span></td>
  <td class="details">{reasons_str}</td>
</tr>
""")
    return f"""
<h2>🚦 Gates（收益门禁）</h2>
<table>
  <thead><tr><th>策略</th><th>状态</th><th>原因</th></tr></thead>
  <tbody>{''.join(rows_html)}</tbody>
</table>
"""


def _render_rows_table(rows: list[dict]) -> str:
    if not rows:
        return ""
    rows_html = []
    for r in rows[:50]:  # 最多展示 50 行
        passed = r.get("passed", False)
        passed_str = "✅" if passed else "❌"
        recall = r.get("recall@3")
        recall_str = f"{recall:.2f}" if recall is not None else "-"
        rows_html.append(f"""
<tr>
  <td class="mono">{html.escape(r.get('case_id', '-'))}</td>
  <td class="mono">{html.escape(r.get('strategy', '-'))}</td>
  <td>{r.get('repetition', 0)}</td>
  <td>{passed_str}</td>
  <td>{recall_str}</td>
  <td class="details">{html.escape(r.get('query', '')[:60])}</td>
  <td class="mono details">{html.escape(str(r.get('actual', []))[:80])}</td>
</tr>
""")
    more = f"<p class='details'>（已展示前 50 行，共 {len(rows)} 行）</p>" if len(rows) > 50 else ""
    return f"""
<h2>📋 详细场景结果</h2>
<table>
  <thead><tr>
    <th>场景 ID</th><th>策略</th><th>重复</th><th>通过</th>
    <th>Recall@3</th><th>查询</th><th>实际召回</th>
  </tr></thead>
  <tbody>{''.join(rows_html)}</tbody>
</table>
{more}
"""


def _render_failures(rows: list[dict]) -> str:
    failures = [r for r in rows if not r.get("passed")]
    if not failures:
        return '<h2>✅ 无失败样本</h2>'
    items = []
    for r in failures[:20]:
        items.append(f"""
<div class="summary">
  <div class="mono" style="color: #d93025;">❌ {html.escape(r.get('case_id', '-'))} / {html.escape(r.get('strategy', '-'))} / rep={r.get('repetition', 0)}</div>
  <div class="details">查询：{html.escape(r.get('query', ''))}</div>
  <div class="details">期望：{html.escape(str(r.get('expected', [])))}</div>
  <div class="details">实际：{html.escape(str(r.get('actual', [])))}</div>
</div>
""")
    return f"""
<h2>❌ 失败样本（{len(failures)} 个）</h2>
{''.join(items)}
"""


def _render_meta(manifest: dict) -> str:
    runtime = manifest.get("runtime", {})
    gates = manifest.get("gates", {})
    limits = manifest.get("limits", [])
    limits_html = "<br>".join(f"• {html.escape(l)}" for l in limits)
    return f"""
<h2>⚙️ 运行元信息</h2>
<div class="summary">
  <div class="details">
    <strong>Runtime:</strong> <code class="mono">{html.escape(json.dumps(runtime, ensure_ascii=False))}</code><br>
    <strong>Gates:</strong> <code class="mono">{html.escape(json.dumps(gates, ensure_ascii=False))}</code><br>
    <strong>Limits:</strong><br>{limits_html}<br>
    <strong>生成时间:</strong> {html.escape(datetime.now(timezone.utc).isoformat())}
  </div>
</div>
"""
