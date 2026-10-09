"""compare.py —— 多 run 对比：把"优化了多少"变成一张可粘贴的表。"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

from eval.paths import RUNS_DIR
from eval.report import _delta_ms, _delta_num, _delta_pp, _f, _index_numbers, _ms, _pct, _table
from eval.store import load_run

METRICS: list[tuple[str, str, str]] = [
    ("Hit@5", "hit@5", "pct"),
    ("Recall@10", "recall@10", "pct"),
    ("MRR@10", "mrr@10", "num"),
    ("答案片段命中（chunk）", "context_hit", "pct"),
    ("拒答准确率（干净集）", "refusal_acc", "pct"),
    ("拒答准确率（原始口径）", "refusal_acc_raw", "pct"),
    ("误拒率", "false_refusal", "pct"),
    ("路由准确率", "route_acc", "pct"),
    ("答案正确率（规则）", "answer_rule", "pct"),
    ("答案正确率（规则+judge）", "answer_contains", "pct"),
    ("TTFT P50", "ttft_p50", "ms"),
    ("TTFT P95", "ttft_p95", "ms"),
    ("Total P50", "total_p50", "ms"),
    ("Total P95", "total_p95", "ms"),
    ("平均输入 tokens", "avg_input_tokens", "num0"),
]


def _format(value: Any, kind: str) -> str:
    if kind == "pct":
        return _pct(value)
    if kind == "ms":
        return _ms(value)
    if kind == "num0":
        return _f(value, ".0f")
    return _f(value, ".3f")


def _delta(current: Any, base: Any, kind: str) -> str:
    if kind == "pct":
        return _delta_pp(current, base)
    if kind == "ms":
        return _delta_ms(current, base)
    if kind == "num0":
        return _delta_num(current, base, 0)
    return _delta_num(current, base)


def compare_cli(args) -> int:
    run_ids = [item.strip() for item in args.runs.split(",") if item.strip()]
    if len(run_ids) < 2:
        raise SystemExit("至少给两个 run：--runs id1,id2")
    runs = [load_run(run_id) for run_id in run_ids]
    missing = [run["run_id"] for run in runs if not run.get("_metrics")]
    if missing:
        raise SystemExit(f"这些 run 没有 metrics.json：{missing}")

    numbers = [_index_numbers(run["_metrics"]) for run in runs]
    header = ["指标"] + [
        f"{run.get('label')}\n`{str(run.get('run_id'))[:15]}`" for run in runs
    ]
    if len(runs) > 1:
        header.append(f"Δ（{runs[-1].get('label')} vs {runs[0].get('label')}）")
    rows = []
    for label, key, kind in METRICS:
        row = [label] + [_format(number.get(key), kind) for number in numbers]
        if len(runs) > 1:
            row.append(_delta(numbers[-1].get(key), numbers[0].get(key), kind))
        rows.append(row)

    info_rows = []
    for run in runs:
        config = (run.get("_metrics") or {}).get("config") or {}
        info_rows.append(
            [
                f"`{run['run_id']}`",
                str(run.get("label")),
                str(run.get("kind")),
                str(run.get("started_at", ""))[:19],
                (run.get("changes") or "（未填写）")[:36],
                f"top_n={config.get('top_n')}, 阈值={config.get('score_threshold')}",
            ]
        )

    lines = [
        "# 评测对比",
        "",
        f"生成时间：{datetime.now().isoformat(timespec='seconds')}",
        "",
        "## 运行信息",
        "",
        _table(["run_id", "label", "kind", "开始时间", "改动", "关键参数"], info_rows),
        "",
        "## 指标对比",
        "",
        _table(header, rows),
        "",
        "> 提升是否可信：同配置连跑两次得到 A/A 噪声地板，只有超过它才算真实提升；"
        "单次 LLM 采样有随机性（答案温度见 run 配置），答案类指标会波动，检索类指标是确定性的。",
        "",
        "## 复现",
        "",
        "```bash",
        *[f"python -X utf8 -m eval.cli report --run {run['run_id']}" for run in runs],
        "```",
        "",
    ]

    out_path = Path(args.out) if args.out else RUNS_DIR / "COMPARE.md"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"\n已写入：{out_path}")
    return 0
