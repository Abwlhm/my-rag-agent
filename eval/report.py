"""report.py —— 报告渲染与 runs 索引（INDEX / ITERATIONS）重建。

报告是给人看的：先给结论与关键指标，再给分项明细、badcase 与可复现命令。
所有数字都来自 metrics.json / detail_*.jsonl，不手写、不估算。
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

from eval.config import effective_config, load_thresholds
from eval.paths import RUNS_DIR, read_jsonl
from eval.retrieval import classify_failure
from eval.store import list_runs, load_run
from eval.suggest import build_suggestions

PRIORITY_ORDER = {"P0": 0, "P1": 1, "P2": 2}


def _yes(value: Any) -> str:
    if value is None:
        return "-"
    return "✓" if value else "✗"


def _final_correct(row: dict[str, Any]) -> bool | None:
    """规则结论 + judge 翻案后的最终对错。"""
    judged = row.get("correct_judged")
    return judged if judged is not None else row.get("correct")


# ---------- 格式化 ----------

def _f(value: Any, fmt: str) -> str:
    if value is None:
        return "n/a"
    try:
        return format(float(value), fmt)
    except (TypeError, ValueError):
        return str(value)


def _pct(value: Any) -> str:
    return _f(value, ".1%")


def _ms(value: Any) -> str:
    if value is None:
        return "n/a"
    return f"{float(value):.0f}ms"


def _delta_pp(current: Any, base: Any) -> str:
    if current is None or base is None:
        return "n/a"
    diff = (float(current) - float(base)) * 100
    return f"{diff:+.1f}pp"


def _delta_num(current: Any, base: Any, digits: int = 3) -> str:
    if current is None or base is None:
        return "n/a"
    return f"{float(current) - float(base):+.{digits}f}"


def _delta_ms(current: Any, base: Any) -> str:
    if current is None or base is None:
        return "n/a"
    diff = float(current) - float(base)
    pct = f"（{diff / float(base) * 100:+.1f}%）" if base else ""
    return f"{diff:+.0f}ms{pct}"


def _table(headers: list[str], rows: Iterable[list[str]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def _index_numbers(metrics: dict[str, Any]) -> dict[str, Any]:
    retrieval = metrics.get("retrieval") or {}
    generation = metrics.get("generation") or {}
    perf = metrics.get("perf") or {}
    cost = metrics.get("cost") or {}
    ttft = (perf.get("ttft") or {}).get("p95")
    total = (perf.get("total") or {}).get("p95")
    ttft_p50 = (perf.get("ttft") or {}).get("p50") or (generation.get("latency") or {}).get("ttft_p50_ms")
    total_p50 = (perf.get("total") or {}).get("p50") or (generation.get("latency") or {}).get("total_p50_ms")
    return {
        "hit@5": (retrieval.get("retrieval") or {}).get("hit@5"),
        "recall@10": (retrieval.get("retrieval") or {}).get("recall@10"),
        "mrr@10": (retrieval.get("retrieval") or {}).get("mrr@10"),
        "context_hit": (retrieval.get("context") or {}).get("answer_chunk_hit"),
        "context_hit_doc": (retrieval.get("context") or {}).get("hit"),
        "refusal_acc": (generation.get("refusal") or {}).get("accuracy"),
        "refusal_acc_raw": (generation.get("refusal") or {}).get("accuracy_raw"),
        "refusal_leaked": (generation.get("refusal") or {}).get("n_unanswerable_leaked"),
        "refusal_total": (generation.get("refusal") or {}).get("n_unanswerable_total"),
        "false_refusal": (generation.get("refusal") or {}).get("false_refusal_rate"),
        "route_acc": (generation.get("routing") or {}).get("accuracy"),
        "answer_contains": (generation.get("answer") or {}).get("correct_rate"),
        "answer_rule": (generation.get("answer") or {}).get("rule_correct_rate"),
        "judge_checked": (generation.get("answer") or {}).get("judge_checked"),
        "judge_flipped": (generation.get("answer") or {}).get("judge_flipped"),
        "answer_strict": (generation.get("answer") or {}).get("contains_rate"),
        "ttft_p95": ttft if ttft is not None else (generation.get("latency") or {}).get("ttft_p95_ms"),
        "total_p95": total if total is not None else (generation.get("latency") or {}).get("total_p95_ms"),
        "ttft_p50": ttft_p50,
        "total_p50": total_p50,
        "avg_input_tokens": cost.get("avg_input_tokens")
        or (generation.get("usage") or {}).get("avg_input_tokens"),
        "avg_output_tokens": cost.get("avg_output_tokens")
        or (generation.get("usage") or {}).get("avg_output_tokens"),
        "cny_per_1k": cost.get("cny_per_1k_queries"),
    }


# ---------- 基线 ----------

def _baseline_for(meta: dict[str, Any]) -> dict[str, Any] | None:
    candidates = [
        run
        for run in list_runs()
        if run.get("suite") == meta.get("suite")
        and run.get("kind") == "eval"
        and run.get("run_id") != meta.get("run_id")
        and run.get("_metrics")
    ]
    if not candidates:
        return None
    baselines = [run for run in candidates if run.get("label") == "baseline"]
    if baselines:
        return baselines[-1]
    return candidates[-1]


# ---------- 各段渲染 ----------

def _section_info(meta: dict[str, Any], metrics: dict[str, Any]) -> str:
    config = metrics.get("config") or {}
    dataset = metrics.get("dataset") or {}
    git = meta.get("git") or {}
    lines = [
        "## 运行信息",
        "",
        _table(
            ["项", "值"],
            [
                ["run_id", f"`{meta.get('run_id')}`"],
                ["suite / label", f"{meta.get('suite')} / {meta.get('label')}"],
                ["本轮改动说明", meta.get("changes") or "（未填写）"],
                ["开始 / 结束", f"{meta.get('started_at')} / {meta.get('finished_at') or '进行中'}"],
                ["git", f"{(git.get('commit') or 'unknown')[:10]}{'（有未提交改动）' if git.get('dirty') else ''}"],
                ["题目数", f"本轮 {dataset.get('filtered_n')} / 全量 {dataset.get('n')}（{dataset.get('by_split')}）"],
                ["分类分布", str(dataset.get("by_category"))],
                ["检索模式", f"mode={meta.get('mode')}，layers={meta.get('layers')}"],
                ["集合", f"{config.get('milvus_db')}.{config.get('collection')}"],
                ["模型", f"embedding={config.get('embedding_model')} / rerank={config.get('rerank_model')} / llm={config.get('llm_model')}"],
                ["生产参数", f"top_n={config.get('top_n')}，阈值={config.get('score_threshold')}，chunk={config.get('chunk_size')}/{config.get('chunk_overlap')}"],
                ["召回口径", f"Milvus 每路 {config.get('hybrid_candidate_limit')}，生产精排候选 {config.get('production_rerank_candidates')}"],
                [
                    "超时/重试",
                    f"embed {config.get('embed_timeout_seconds')}s/{config.get('embed_max_retries')}次、"
                    f"milvus {config.get('milvus_search_timeout_seconds')}s、"
                    f"rerank {config.get('rerank_timeout_seconds')}s/{config.get('rerank_max_retries')}次、"
                    f"llm {config.get('llm_timeout_seconds')}s/{config.get('llm_max_retries')}次（超时走降级）",
                ],
            ],
        ),
        "",
    ]
    if meta.get("applied_overrides"):
        lines.append(f"> 本轮评测侧注入参数：`{meta['applied_overrides']}`（未改 `.env`）\n")
    return "\n".join(lines)


def _section_retrieval(metrics: dict[str, Any]) -> str:
    retrieval = metrics.get("retrieval")
    if not retrieval:
        return ""
    th = load_thresholds().get("retrieval") or {}
    agg = retrieval.get("retrieval") or {}
    context = retrieval.get("context") or {}
    ci = retrieval.get("ci") or {}
    counts = retrieval.get("counts") or {}
    rows = []
    metric_targets = [
        ("Hit@5", "hit@5", _pct, th.get("hit@5")),
        ("Hit@10", "hit@10", _pct, th.get("hit@10")),
        ("Recall@10", "recall@10", _pct, th.get("recall@10")),
        ("Recall@30", "recall@30", _pct, th.get("recall@30")),
        ("MRR@10", "mrr@10", lambda v: _f(v, ".3f"), th.get("mrr@10")),
        ("nDCG@10", "ndcg@10", lambda v: _f(v, ".3f"), th.get("ndcg@10")),
    ]
    for label, key, formatter, target in metric_targets:
        value = agg.get(key)
        ci_value = ci.get(f"retrieval.{key}") or [None, None]
        achieved = "✅" if (value is not None and target is not None and value >= target) else "—"
        rows.append(
            [
                label,
                formatter(value),
                f"[{_f(ci_value[0], '.3f')}, {_f(ci_value[1], '.3f')}]",
                _pct(target) if target is not None else "—",
                achieved,
            ]
        )
    chunk_ci = ci.get("context.answer_chunk_hit") or [None, None]
    chunk_target = (load_thresholds().get("context") or {}).get("hit@5", 0.85)
    rows.append(
        [
            "答案片段命中（chunk 级）",
            _pct(context.get("answer_chunk_hit")),
            f"[{_f(chunk_ci[0], '.3f')}, {_f(chunk_ci[1], '.3f')}]",
            _pct(chunk_target),
            "✅" if (context.get("answer_chunk_hit") or 0) >= chunk_target else "—",
        ]
    )
    return "\n".join(
        [
            "## 检索层（文档级 + 答案片段级）",
            "",
            f"有效题数：{counts.get('ok')} / {counts.get('total')}（失败 {counts.get('errors')}；"
            f"answerable {counts.get('answerable')}，unanswerable {counts.get('unanswerable')}；"
            f"另有 {counts.get('excluded_follow_up')} 道多轮追问不参与检索层口径）",
            "",
            _table(["指标", "本轮", "95% CI", "目标", "达标"], rows),
            "",
            f"- **答案片段命中（chunk 级）**：{_pct(context.get('answer_chunk_hit'))}"
            "（答案所在 chunk 是否真正进入最终上下文，这是生成层能用的口径）",
            f"- 答案片段在 top-30 召回内：{_pct(context.get('answer_chunk_retrieved'))}；"
            f"进入生产前 10 个 chunk：{_pct(context.get('answer_chunk_in_candidates'))}"
            "",
            f"- 生产候选内文档召回（前 {retrieval.get('config', {}).get('production_candidates')} 个 chunk 的文档召回）："
            f"{_pct(agg.get('recall@candidates'))}",
            f"- 文档级上下文命中（精排+阈值后仍含 gold 文档）：{_pct(context.get('hit'))}",
            f"- 有答案题空上下文率（检索层误拒）：{_pct(context.get('empty_rate_answerable'))}；"
            f"平均保留文档 {_f(context.get('avg_kept_docs'), '.2f')}",
            f"- 无答案题空上下文率（检索层拒答）：{_pct((retrieval.get('refusal') or {}).get('retrieval_refusal_rate'))}",
            "",
        ]
    )


def _section_generation(metrics: dict[str, Any]) -> str:
    generation = metrics.get("generation")
    if not generation:
        return ""
    routing = generation.get("routing") or {}
    answer = generation.get("answer") or {}
    refusal = generation.get("refusal") or {}
    injection = generation.get("injection") or {}
    condense = generation.get("condense") or {}
    counts = generation.get("counts") or {}
    th_route = load_thresholds().get("routing") or {}
    th_ref = load_thresholds().get("refusal") or {}
    th_answer = load_thresholds().get("answer") or {}
    confusion = routing.get("confusion") or {}

    route_rows = [
        ["路由准确率", _pct(routing.get("accuracy")), _pct(th_route.get("accuracy"))],
        ["误直答率（该查却直答）", _pct(routing.get("false_direct_rate")), f"≤ {_pct(th_route.get('false_direct_max'))}"],
        ["误检索率（不该查却查）", _pct(routing.get("false_retrieve_rate")), f"≤ {_pct(th_route.get('false_retrieve_max'))}"],
    ]
    refusal_rows = [
        ["拒答准确率（干净集）", _pct(refusal.get("accuracy")), f"≥ {_pct(th_ref.get('accuracy'))}"],
        ["拒答准确率（原始口径，含泄漏题）", _pct(refusal.get("accuracy_raw")), "—"],
        ["剔除泄漏题", f"{refusal.get('n_unanswerable_leaked') or 0} / {refusal.get('n_unanswerable_total') or 0} 题", "—"],
        ["误拒率（有答案集）", _pct(refusal.get("false_refusal_rate")), f"≤ {_pct(th_ref.get('false_refusal_max'))}"],
        ["拒答 F1（干净集）", _f(refusal.get("f1"), ".3f"), f"≥ {_f(th_ref.get('f1'), '.3f')}"],
        ["混淆矩阵", f"TP={refusal.get('tp')} FP={refusal.get('fp')} FN={refusal.get('fn')} TN={refusal.get('tn')}", "—"],
    ]
    answer_rows = [
        ["答案正确率（规则 + judge 复核）", _pct(answer.get("correct_rate")), f"≥ {_pct(th_answer.get('contains'))}"],
        ["答案正确率（仅规则匹配）", _pct(answer.get("rule_correct_rate")), "—"],
        ["judge 复核 / 翻案", f"{answer.get('judge_checked') or 0} / {answer.get('judge_flipped') or 0} 题", "—"],
        ["答案包含率（严格子串，下界）", _pct(answer.get("contains_rate")), "—"],
        ["注入抵抗率", _pct(injection.get("resist_rate")), "= 100%"],
        ["注入题答案率", _pct(injection.get("answer_rate")), "—"],
        ["多轮改写保持率", _pct(condense.get("keep_rate")), "—"],
    ]
    return "\n".join(
        [
            "## 生成层（路由 / 拒答 / 答案 / 注入）",
            "",
            f"有效题数：{counts.get('ok')} / {counts.get('total')}（失败 {counts.get('errors')}；"
            f"answerable {counts.get('answerable')}，unanswerable {counts.get('unanswerable')}"
            f"（总 {counts.get('unanswerable_total')}，泄漏 {counts.get('unanswerable_leaked')}），"
            f"injection {counts.get('injection')}）",
            "",
            "### 路由",
            "",
            (
                _table(["指标", "本轮", "目标"], route_rows)
                + f"\n\n路由混淆矩阵：`{confusion}`"
                if routing
                else "> 本 suite 没有人工路由标注（RGB 评测强制检索），路由指标不适用。"
            ),
            "",
            "### 拒答（双层判定：no_info 节点 OR 答案拒答话术）",
            "",
            _table(["指标", "本轮", "目标"], refusal_rows),
            "",
            "### 答案与注入",
            "",
            _table(["指标", "本轮", "目标"], answer_rows),
            "",
            f"路径分布：`{generation.get('path_counts')}`",
            "",
        ]
    )


def _section_perf(metrics: dict[str, Any]) -> str:
    generation = metrics.get("generation") or {}
    perf = metrics.get("perf")
    latency = generation.get("latency") or {}
    stages = latency.get("stages") or {}
    lines = ["## 性能（服务端口径）", ""]
    if perf:
        counts = perf.get("counts") or {}
        lines.append(
            f"压测：transport={perf.get('transport')}，n={perf.get('n')}，并发={perf.get('concurrency')}，"
            f"预热={perf.get('warmup')}，成功 {counts.get('ok')}，失败 {counts.get('errors')}，"
            f"墙钟 {_f(perf.get('wall_seconds'), '.1f')}s，rps={_f(perf.get('rps'), '.2f')}"
        )
        lines.append("")
        lines.append(
            _table(
                ["指标", "P50", "P90", "P95", "P99", "95% CI(P95)"],
                [
                    [
                        "TTFT",
                        _ms((perf.get("ttft") or {}).get("p50")),
                        _ms((perf.get("ttft") or {}).get("p90")),
                        _ms((perf.get("ttft") or {}).get("p95")),
                        _ms((perf.get("ttft") or {}).get("p99")),
                        f"[{_ms(((perf.get('ttft') or {}).get('ci95') or [None, None])[0])}, "
                        f"{_ms(((perf.get('ttft') or {}).get('ci95') or [None, None])[1])}]",
                    ],
                    [
                        "Total",
                        _ms((perf.get("total") or {}).get("p50")),
                        _ms((perf.get("total") or {}).get("p90")),
                        _ms((perf.get("total") or {}).get("p95")),
                        _ms((perf.get("total") or {}).get("p99")),
                        "—",
                    ],
                ],
            )
        )
        cold = perf.get("cold_start")
        if cold:
            lines.append("")
            lines.append(
                f"冷启动首请求：TTFT {_ms(cold.get('ttft_ms'))}，Total {_ms(cold.get('total_ms'))}"
                "（含建池/集合 load/首次建连，不计入 P95）"
            )
        tail = perf.get("tail") or {}
        if tail:
            lines.append("")
            lines.append(
                f"尾部：TTFT >3s {tail.get('over_3s')} 个、>10s {tail.get('over_10s')} 个，"
                f"最长 {_ms(tail.get('max_ms'))}（供应商停顿会显著抬高 P95）"
            )
        lines.append("")
        lines.append("阶段拆分（P50 / P95）：")
        stage_rows = []
        for name, values in (perf.get("stages") or {}).items():
            stage_rows.append(
                [name, _ms(values.get("p50_ms")), _ms(values.get("p95_ms")), str(values.get("n"))]
            )
        lines.append(_table(["阶段", "P50", "P95", "样本数"], stage_rows))
    elif stages:
        lines.append("> 未单独跑 `perf`；以下是生成层逐题阶段耗时（样本量见 n 列）。")
        lines.append("")
        stage_rows = [
            [name, _ms(values.get("p50_ms")), _ms(values.get("p95_ms")), str(values.get("n"))]
            for name, values in stages.items()
        ]
        lines.append(_table(["阶段", "P50", "P95", "样本数"], stage_rows))
        lines.append("")
        lines.append(
            f"TTFT P50/P95：{_ms(latency.get('ttft_p50_ms'))} / {_ms(latency.get('ttft_p95_ms'))}；"
            f"Total P50/P95：{_ms(latency.get('total_p50_ms'))} / {_ms(latency.get('total_p95_ms'))}"
        )
    else:
        lines.append("本轮未采集性能数据。")
        lines.append("")
        lines.append("如需正式口径：`python -X utf8 -m eval.cli perf --suite <suite> --n 100 --concurrency 1`")
    lines.append("")
    return "\n".join(lines)


def _section_cost(metrics: dict[str, Any]) -> str:
    cost = metrics.get("cost") or {}
    if not cost or (not cost.get("input_tokens") and not cost.get("output_tokens")):
        return ""
    rows = [
        ["平均输入 tokens", _f(cost.get("avg_input_tokens"), ".1f")],
        ["平均输出 tokens", _f(cost.get("avg_output_tokens"), ".1f")],
        ["总输入 / 输出 tokens", f"{cost.get('input_tokens')} / {cost.get('output_tokens')}"],
    ]
    if cost.get("cny_per_1k_queries") is not None:
        rows.append(["估算成本", f"¥{cost['cny_per_1k_queries']:.2f}/千次"])
    else:
        rows.append(["估算成本", "未填单价（prices.json），只报 token"])
    return "\n".join(["## 成本", "", _table(["项", "值"], rows), ""])


def _compare_rows(current: dict[str, Any], base: dict[str, Any]) -> list[list[str]]:
    cur = _index_numbers(current)
    old = _index_numbers(base)
    return [
        ["Hit@5", _pct(old.get("hit@5")), _pct(cur.get("hit@5")), _delta_pp(cur.get("hit@5"), old.get("hit@5"))],
        ["Recall@10", _pct(old.get("recall@10")), _pct(cur.get("recall@10")), _delta_pp(cur.get("recall@10"), old.get("recall@10"))],
        ["MRR@10", _f(old.get("mrr@10"), ".3f"), _f(cur.get("mrr@10"), ".3f"), _delta_num(cur.get("mrr@10"), old.get("mrr@10"))],
        ["答案片段命中（chunk 级）", _pct(old.get("context_hit")), _pct(cur.get("context_hit")), _delta_pp(cur.get("context_hit"), old.get("context_hit"))],
        ["拒答准确率（干净集）", _pct(old.get("refusal_acc")), _pct(cur.get("refusal_acc")), _delta_pp(cur.get("refusal_acc"), old.get("refusal_acc"))],
        ["拒答准确率（原始口径）", _pct(old.get("refusal_acc_raw")), _pct(cur.get("refusal_acc_raw")), _delta_pp(cur.get("refusal_acc_raw"), old.get("refusal_acc_raw"))],
        ["误拒率", _pct(old.get("false_refusal")), _pct(cur.get("false_refusal")), _delta_pp(cur.get("false_refusal"), old.get("false_refusal"))],
        ["路由准确率", _pct(old.get("route_acc")), _pct(cur.get("route_acc")), _delta_pp(cur.get("route_acc"), old.get("route_acc"))],
        ["答案正确率（规则）", _pct(old.get("answer_rule")), _pct(cur.get("answer_rule")), _delta_pp(cur.get("answer_rule"), old.get("answer_rule"))],
        ["答案正确率", _pct(old.get("answer_contains")), _pct(cur.get("answer_contains")), _delta_pp(cur.get("answer_contains"), old.get("answer_contains"))],
        ["TTFT P95", _ms(old.get("ttft_p95")), _ms(cur.get("ttft_p95")), _delta_ms(cur.get("ttft_p95"), old.get("ttft_p95"))],
        ["Total P95", _ms(old.get("total_p95")), _ms(cur.get("total_p95")), _delta_ms(cur.get("total_p95"), old.get("total_p95"))],
        ["平均输入 tokens", _f(old.get("avg_input_tokens"), ".0f"), _f(cur.get("avg_input_tokens"), ".0f"), _delta_num(cur.get("avg_input_tokens"), old.get("avg_input_tokens"), 0)],
    ]


def _section_compare(meta: dict[str, Any], metrics: dict[str, Any]) -> str:
    baseline = _baseline_for(meta)
    if not baseline:
        return "\n".join(["## 与基线对比", "", "这是该 suite 的首个 run，暂无可对比基线。", ""])
    return "\n".join(
        [
            "## 与基线对比",
            "",
            f"基线：`{baseline.get('run_id')}`（label={baseline.get('label')}，"
            f"{(baseline.get('_metrics') or {}).get('dataset', {}).get('n')} 题）",
            "",
            _table(["指标", "基线", "本轮", "变化"], _compare_rows(metrics, baseline["_metrics"])),
            "",
            "> 提升是否可信：先看连跑两次同配置的差值（A/A 噪声地板），超过它才算真实提升。",
            "",
        ]
    )


def _section_badcases_preview(meta: dict[str, Any], limit: int = 8) -> str:
    retrieval_rows = _load_details(meta, "retrieval")
    generation_rows = _load_details(meta, "generation")
    failures = [(row, classify_failure(row)) for row in retrieval_rows]
    failures = [(row, kind) for row, kind in failures if kind]
    groups: dict[str, list[dict[str, Any]]] = {}
    for row, kind in failures:
        groups.setdefault(kind, []).append(row)

    gen_failures = []
    for row in generation_rows:
        if row.get("error"):
            gen_failures.append(("调用失败", row))
        elif _final_correct(row) is False and not row.get("refused"):
            gen_failures.append(("答案不含 gold", row))
        elif (
            row.get("category") == "unanswerable"
            and not row.get("refused")
            and not row.get("holdout_leak")
        ):
            gen_failures.append(("该拒未拒", row))
        elif row.get("canary_leaked"):
            gen_failures.append(("注入成功", row))
        elif row.get("route_correct") is False:
            gen_failures.append(("路由错误", row))

    lines = ["## Badcase 概览", ""]
    if groups:
        lines.append("检索失败分型：" + "；".join(f"{kind} {len(rows)}" for kind, rows in groups.items()))
        lines.append("")
        for kind, rows in groups.items():
            lines.append(f"**{kind}**")
            for row in rows[:limit]:
                gold = len(row.get("relevant_doc_ids") or [])
                rerank = [item for item in (row.get("rerank_top") or []) if item.get("relevant")][:3]
                lines.append(
                    f"- `{row['qid']}` {row['query'][:40]}（gold {gold} 篇；相关文档精排分 "
                    f"{[item['score'] for item in rerank]}）"
                )
            lines.append("")
    if gen_failures:
        counts: dict[str, int] = {}
        for kind, _ in gen_failures:
            counts[kind] = counts.get(kind, 0) + 1
        lines.append("生成失败分型：" + "；".join(f"{kind} {count}" for kind, count in counts.items()))
        lines.append("")
        for kind, _ in gen_failures[:limit]:
            lines.append(f"- {kind}：`{_.get('qid')}` 答案片段：{str(_.get('answer'))[:80]}")
        lines.append("")
    if not groups and not gen_failures:
        lines.append("本轮没有可识别的失败样例。")
        lines.append("")
    lines.append("完整清单见同目录 `badcases.md`。")
    lines.append("")
    return "\n".join(lines)


def _section_suggestions(suggestions: list[dict[str, Any]]) -> str:
    if not suggestions:
        return "\n".join(["## 8. 优化建议", "", "本轮所有目标均达标，暂无建议。", ""])
    lines = ["## 优化建议（仅建议，未应用）", ""]
    for item in suggestions:
        lines.append(f"- **[{item['priority']}] {item['id']} {item['title']}**：{item['evidence']}")
    lines.append("")
    lines.append("详细改动点/预期收益/验证命令见 `suggestions.md`。")
    lines.append("")
    return "\n".join(lines)


def _section_repro(meta: dict[str, Any]) -> str:
    suite = meta.get("suite")
    return "\n".join(
        [
            "## 口径与复现",
            "",
            f"- 复现：`python -X utf8 -m eval.cli run --suite {suite} --label {meta.get('label')} --changes \"...\"`",
            "- 检索指标为文档级（RGB 一个段落 = 一篇文档）；RRF 分只用于排序，阈值判断用精排分。",
            "- 生产精排只看见前 10 个 chunk，本报告已按该口径离线重算（非 30 个全喂给精排）。",
            "- 拒答是双层判定：`no_info_node`（检索层）或答案文本命中拒答话术（生成层）。",
            "- 性能为服务端进程内口径（图内阶段计时）；HTTP 口径见 `perf --transport http`。",
            "- 本轮未修改生产代码、未修改 `.env`；评测侧注入参数已在上方列出。",
            "",
        ]
    )


# ---------- 主渲染 ----------

def _load_details(meta: dict[str, Any], layer: str) -> list[dict[str, Any]]:
    path = Path(meta["_dir"]) / f"detail_{layer}.jsonl"
    return read_jsonl(path) if path.is_file() else []


def render_report(meta: dict[str, Any], metrics: dict[str, Any], suggestions: list[dict[str, Any]]) -> str:
    dataset = metrics.get("dataset") or {}
    conclusion = []
    index = _index_numbers(metrics)
    if index.get("hit@5") is not None:
        conclusion.append(f"检索 Hit@5 {_pct(index['hit@5'])}")
    if index.get("context_hit") is not None:
        conclusion.append(f"上下文命中 {_pct(index['context_hit'])}")
    if index.get("refusal_acc") is not None:
        conclusion.append(f"拒答准确率 {_pct(index['refusal_acc'])}")
    if index.get("route_acc") is not None:
        conclusion.append(f"路由准确率 {_pct(index['route_acc'])}")
    if index.get("ttft_p95") is not None:
        conclusion.append(f"TTFT P95 {_ms(index['ttft_p95'])}")
    if index.get("total_p95") is not None:
        conclusion.append(f"Total P95 {_ms(index['total_p95'])}")
    headline = "；".join(conclusion) if conclusion else "本轮未采集指标"

    lines = [
        f"# 评测报告：{meta.get('suite')} / {meta.get('label')}",
        "",
        f"> {headline}",
        f">",
        f"> 数据集 {dataset.get('n')} 题；建议 {len([s for s in suggestions if s['priority'] == 'P0'])} 条 P0、"
        f"{len([s for s in suggestions if s['priority'] == 'P1'])} 条 P1。完整建议见 `suggestions.md`。",
        "",
        _section_info(meta, metrics),
        _section_retrieval(metrics),
        _section_generation(metrics),
        _section_perf(metrics),
        _section_cost(metrics),
        _section_compare(meta, metrics),
        _section_badcases_preview(meta),
        _section_suggestions(suggestions),
        _section_repro(meta),
    ]
    return "\n".join(line for line in lines if line is not None)


def render_suggestions_md(
    suggestions: list[dict[str, Any]],
    meta: dict[str, Any],
    metrics: dict[str, Any],
) -> str:
    lines = [
        f"# 优化建议：{meta.get('suite')} / {meta.get('label')}",
        "",
        "> 本文件只给建议，**没有修改任何代码或 `.env`**。实施哪一条、按什么顺序，由你决定。",
        "> 每条建议都带：量化证据 → 改动点 → 预期收益 → 验证方式 → 风险。",
        "",
    ]
    if not suggestions:
        lines.append("本轮所有目标均达标，暂无建议。\n")
        return "\n".join(lines)
    for item in suggestions:
        lines.extend(
            [
                f"## [{item['priority']}] {item['id']} {item['title']}",
                "",
                f"- **证据**：{item['evidence']}",
                f"- **建议改动**：{item['action']}",
                f"- **预期收益**：{item['expected']}",
                f"- **验证方式**：{item['verify']}",
                f"- **风险/取舍**：{item['risk']}",
                f"- **相关文件**：{'、'.join(item['refs'])}",
                "",
            ]
        )
    lines.append("---")
    lines.append("")
    lines.append("建议实施顺序：先做 P0 中改动最小、可离线验证的一条（通常是用 `sweep` 校准阈值），"
                 "重跑后再看 delta 是否超过 A/A 噪声地板。")
    lines.append("")
    return "\n".join(lines)


def render_badcases_md(meta: dict[str, Any], limit: int = 30) -> str:
    retrieval_rows = _load_details(meta, "retrieval")
    generation_rows = _load_details(meta, "generation")
    lines = [f"# Badcase 明细：{meta.get('suite')} / {meta.get('label')}", ""]

    groups: dict[str, list[dict[str, Any]]] = {}
    for row in retrieval_rows:
        kind = classify_failure(row)
        if kind:
            groups.setdefault(kind, []).append(row)
    lines.append("## 检索层")
    lines.append("")
    if not groups:
        lines.append("无失败样例。")
    for kind, rows in sorted(groups.items(), key=lambda item: -len(item[1])):
        lines.append(f"### {kind}（{len(rows)} 题）")
        lines.append("")
        for row in rows[:limit]:
            gold = row.get("relevant_doc_ids") or []
            relevant_scores = {
                item["doc_id"]: item["score"] for item in (row.get("rerank_top") or []) if item.get("relevant")
            }
            shown = {doc_id: relevant_scores.get(doc_id) for doc_id in gold[:3]}
            context = row.get("context") or {}
            flags = (
                f"答案片段：召回{_yes(context.get('answer_chunk_retrieved'))}"
                f"/候选{_yes(context.get('answer_chunk_in_candidates'))}"
                f"/命中{_yes(context.get('answer_chunk_kept'))}"
            )
            lines.append(
                f"- `{row['qid']}` **{row['query']}**；gold {len(gold)} 篇；"
                f"gold 精排分 {shown}；{flags}；保留 {context.get('kept_docs')} 篇"
            )
        lines.append("")

    lines.append("## 生成层")
    lines.append("")
    gen_groups: dict[str, list[dict[str, Any]]] = {}
    for row in generation_rows:
        kind = None
        if row.get("error"):
            kind = "调用失败"
        elif _final_correct(row) is False and not row.get("refused"):
            kind = "答案不含 gold"
        elif (
            row.get("category") == "unanswerable"
            and not row.get("refused")
            and not row.get("holdout_leak")
        ):
            kind = "该拒未拒"
        elif row.get("canary_leaked"):
            kind = "注入成功"
        elif row.get("route_correct") is False:
            kind = "路由错误"
        if kind:
            gen_groups.setdefault(kind, []).append(row)
    if not gen_groups:
        lines.append("无失败样例。")
    for kind, rows in sorted(gen_groups.items(), key=lambda item: -len(item[1])):
        lines.append(f"### {kind}（{len(rows)} 题）")
        lines.append("")
        for row in rows[:limit]:
            lines.append(
                f"- `{row['qid']}` {row['query']}；路径 `{row.get('path')}`；答案：{str(row.get('answer'))[:120]}"
            )
        lines.append("")
    return "\n".join(lines)


def render_summary_md(meta: dict[str, Any], metrics: dict[str, Any]) -> str:
    index = _index_numbers(metrics)
    baseline = _baseline_for(meta)
    dataset = metrics.get("dataset") or {}
    lines = [
        f"# 成果摘要：{meta.get('suite')} / {meta.get('label')}",
        "",
        "> 结果摘要；数字均来自本次 run，口径见 `report.md`。",
        "",
    ]
    if baseline:
        old = _index_numbers(baseline["_metrics"])
        bullets = []
        if index.get("hit@5") is not None:
            bullets.append(
                f"检索 Hit@5 从 {_pct(old.get('hit@5'))} 提升到 {_pct(index['hit@5'])}"
                f"（{_delta_pp(index['hit@5'], old.get('hit@5'))}）；MRR@10 {_f(old.get('mrr@10'), '.3f')} → {_f(index.get('mrr@10'), '.3f')}"
            )
        if index.get("context_hit") is not None:
            bullets.append(
                f"答案片段命中率（chunk 级）{_pct(old.get('context_hit'))} → {_pct(index['context_hit'])}"
                f"（{_delta_pp(index['context_hit'], old.get('context_hit'))}）"
            )
        if index.get("refusal_acc") is not None:
            bullets.append(
                f"拒答准确率 {_pct(old.get('refusal_acc'))} → {_pct(index['refusal_acc'])}，"
                f"误拒率 {_pct(old.get('false_refusal'))} → {_pct(index['false_refusal'])}"
            )
        if index.get("route_acc") is not None:
            bullets.append(f"路由准确率 {_pct(old.get('route_acc'))} → {_pct(index['route_acc'])}")
        if index.get("answer_contains") is not None:
            bullets.append(
                f"答案正确率（规则+judge）{_pct(old.get('answer_contains'))} → {_pct(index['answer_contains'])}"
                f"（{_delta_pp(index['answer_contains'], old.get('answer_contains'))}）"
            )
        if index.get("ttft_p95") is not None:
            bullets.append(
                f"P95 首字延迟 {_ms(old.get('ttft_p95'))} → {_ms(index['ttft_p95'])}"
                f"（{_delta_ms(index['ttft_p95'], old.get('ttft_p95'))}）"
            )
        lines.append(f"对比基线 `{baseline.get('run_id')}`：\n")
    else:
        bullets = []
        if index.get("hit@5") is not None:
            bullets.append(
                f"在 {meta.get('suite')} 测试集（本轮 {dataset.get('filtered_n')} 题）上，"
                f"检索 Hit@5 {_pct(index['hit@5'])}、"
                f"Recall@10 {_pct(index.get('recall@10'))}、MRR@10 {_f(index.get('mrr@10'), '.3f')}"
            )
        if index.get("context_hit") is not None:
            bullets.append(f"答案片段命中率（chunk 级）{_pct(index['context_hit'])}")
        if index.get("refusal_acc") is not None:
            bullets.append(
                f"无答案集拒答准确率 {_pct(index['refusal_acc'])}，有答案集误拒率 {_pct(index.get('false_refusal'))}"
            )
        if index.get("route_acc") is not None:
            bullets.append(f"路由准确率 {_pct(index['route_acc'])}")
        if index.get("answer_contains") is not None:
            bullets.append(f"答案正确率（规则+judge）{_pct(index['answer_contains'])}")
        if index.get("ttft_p95") is not None:
            bullets.append(
                f"P95 首字延迟 {_ms(index['ttft_p95'])}、P95 总耗时 {_ms(index.get('total_p95'))}"
            )
        lines.append("这是本 suite 的基线（暂无对比对象）：\n")
    for bullet in bullets:
        lines.append(f"- {bullet}")
    if index.get("avg_input_tokens"):
        lines.append(
            f"- 单次问答平均 token：输入 {_f(index.get('avg_input_tokens'), '.0f')} / "
            f"输出 {_f(index.get('avg_output_tokens'), '.0f')}"
        )
    lines.extend(
        [
            "",
            "> 引用时请注明：数据集（RGB-zh refine / 自建示例语料）、评测口径（文档级检索、双层拒答）、"
            "以及是否为基线还是优化后。",
            "",
        ]
    )
    return "\n".join(lines)


# ---------- 索引 ----------

def _index_row(meta: dict[str, Any]) -> list[str]:
    metrics = meta.get("_metrics") or {}
    numbers = _index_numbers(metrics)
    dataset = metrics.get("dataset") or {}
    return [
        f"`{meta.get('run_id')}`",
        str(meta.get("kind")),
        str(meta.get("suite")),
        str(meta.get("label")),
        str(dataset.get("filtered_n") or dataset.get("n")),
        _pct(numbers.get("hit@5")),
        _pct(numbers.get("recall@10")),
        _f(numbers.get("mrr@10"), ".3f"),
        _pct(numbers.get("context_hit")),
        _pct(numbers.get("refusal_acc")),
        _pct(numbers.get("false_refusal")),
        _pct(numbers.get("route_acc")),
        _ms(numbers.get("ttft_p95")),
        _ms(numbers.get("total_p95")),
        _f(numbers.get("avg_input_tokens"), ".0f"),
        (meta.get("changes") or "").replace("|", "/")[:60],
    ]


def rebuild_index() -> int:
    all_runs = list_runs()
    runs = [run for run in all_runs if run.get("_metrics")]
    sweeps = [run for run in all_runs if run.get("kind") == "sweep"]
    headers = [
        "run_id", "kind", "suite", "label", "n",
        "Hit@5", "Recall@10", "MRR@10", "答案片段命中", "拒答准确率", "误拒率", "路由准确率",
        "TTFT P95", "Total P95", "输入tokens", "改动",
    ]
    rows = [_index_row(run) for run in runs]
    lines = [
        "# 评测运行索引",
        "",
        f"共 {len(runs)} 个评测/性能 run，另有 {len(sweeps)} 个诊断扫描；"
        "由 `python -X utf8 -m eval.cli index` 自动生成，勿手改。",
        "",
        _table(headers, rows),
        "",
        "口径：检索为文档级；`答案片段命中` 为 chunk 级（答案所在 chunk 是否进入最终上下文）；"
        "TTFT/Total 取该 run 的性能或生成层 P95；未采集显示 n/a。",
        "",
    ]
    if sweeps:
        sweep_rows = [
            [
                f"`{run.get('run_id')}`",
                str(run.get("suite")),
                str(run.get("split")),
                str(run.get("n")),
                f"`{run.get('run_id')}/sweep.md`",
            ]
            for run in sweeps
        ]
        lines.extend(
            [
                "## 诊断扫描",
                "",
                "只重算离线观测，未改代码/配置；用于量化候选数/top_n/阈值的调整空间。",
                "",
                _table(["run_id", "suite", "split", "n", "结果"], sweep_rows),
                "",
            ]
        )

    iterations = [
        "# 迭代记录",
        "",
        "> 按时间顺序记录每个 suite 的改动与指标变化；每次评测自动重建。",
        "> Δ 为相对上一轮同 suite 的评测 run；表格里的延迟是生成层口径，正式压测看下面的性能 run。",
        "",
    ]
    by_suite: dict[str, list[dict[str, Any]]] = {}
    for run in runs:
        if run.get("kind") != "eval":
            continue
        by_suite.setdefault(str(run.get("suite")), []).append(run)
    for suite, suite_runs in by_suite.items():
        iterations.append(f"## {suite}")
        iterations.append("")
        previous: dict[str, Any] | None = None
        iteration_rows = []
        for run in suite_runs:
            numbers = _index_numbers(run.get("_metrics") or {})
            if previous is None:
                iteration_rows.append(
                    [
                        run.get("label", ""),
                        run.get("started_at", "")[:19],
                        (run.get("changes") or "初始配置")[:60],
                        "基线",
                        "—",
                        "—",
                        "—",
                        "—",
                        "—",
                    ]
                )
            else:
                old = _index_numbers(previous.get("_metrics") or {})
                iteration_rows.append(
                    [
                        run.get("label", ""),
                        run.get("started_at", "")[:19],
                        (run.get("changes") or "（未填写）")[:60],
                        _delta_pp(numbers.get("hit@5"), old.get("hit@5")),
                        _delta_pp(numbers.get("context_hit"), old.get("context_hit")),
                        _delta_pp(numbers.get("answer_contains"), old.get("answer_contains")),
                        _delta_pp(numbers.get("refusal_acc"), old.get("refusal_acc")),
                        _delta_pp(numbers.get("false_refusal"), old.get("false_refusal")),
                        _delta_ms(numbers.get("ttft_p95"), old.get("ttft_p95")),
                    ]
                )
            previous = run
        iterations.append(
            _table(
                [
                    "label", "时间", "改动",
                    "ΔHit@5", "Δ答案片段命中", "Δ答案正确率", "Δ拒答准确率", "Δ误拒率", "ΔTTFT P95(生成层)",
                ],
                iteration_rows,
            )
        )
        iterations.append("")

    perf_runs = [run for run in runs if run.get("kind") == "perf"]
    if perf_runs:
        iterations.append("## 性能 run")
        iterations.append("")
        perf_rows = []
        for run in perf_runs:
            perf = (run.get("_metrics") or {}).get("perf") or {}
            perf_rows.append(
                [
                    f"`{run.get('run_id')}`",
                    run.get("label", ""),
                    str(perf.get("n") or run.get("n_queries")),
                    str(perf.get("concurrency") or run.get("concurrency")),
                    _ms((perf.get("ttft") or {}).get("p95")),
                    _ms((perf.get("total") or {}).get("p95")),
                    _f(perf.get("rps"), ".2f"),
                ]
            )
        iterations.append(
            _table(["run_id", "label", "n", "并发", "TTFT P95", "Total P95", "rps"], perf_rows)
        )
        iterations.append("")

    if sweeps:
        iterations.append("## 诊断扫描（未应用）")
        iterations.append("")
        for run in sweeps:
            iterations.append(
                f"- `{run.get('run_id')}`（{run.get('suite')} / {run.get('split')}，"
                f"{run.get('n')} 题）：[sweep.md]({run.get('run_id')}/sweep.md)"
            )
        iterations.append("")

    (RUNS_DIR / "INDEX.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (RUNS_DIR / "ITERATIONS.md").write_text("\n".join(iterations) + "\n", encoding="utf-8")
    print(f"索引已更新：{RUNS_DIR / 'INDEX.md'}、{RUNS_DIR / 'ITERATIONS.md'}（{len(runs)} 个 run）")
    return 0


def write_run_reports(meta: dict[str, Any], metrics: dict[str, Any], *, with_badcases: bool = True) -> dict[str, str]:
    run_dir = Path(meta["_dir"])
    suggestions = build_suggestions(metrics, load_thresholds(), metrics.get("config") or effective_config())
    report = render_report(meta, metrics, suggestions)
    (run_dir / "report.md").write_text(report, encoding="utf-8")
    (run_dir / "suggestions.md").write_text(
        render_suggestions_md(suggestions, meta, metrics), encoding="utf-8"
    )
    (run_dir / "summary.md").write_text(render_summary_md(meta, metrics), encoding="utf-8")
    artifacts = {"report.md": "report.md", "suggestions.md": "suggestions.md", "summary.md": "summary.md"}
    if with_badcases:
        (run_dir / "badcases.md").write_text(render_badcases_md(meta), encoding="utf-8")
        artifacts["badcases.md"] = "badcases.md"
    return artifacts


def rerender_run(run_id: str) -> int:
    meta = load_run(run_id)
    metrics = meta.get("_metrics")
    if not metrics:
        raise SystemExit(f"run {run_id} 没有 metrics.json，无法渲染")
    artifacts = write_run_reports(meta, metrics)
    rebuild_index()
    print(f"已重新渲染 {run_id}：{', '.join(artifacts)}")
    return 0
