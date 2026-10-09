"""runner.py —— 一次评测（run）的编排：检索层 → 生成层 → 指标 → 报告 → 索引。"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Sequence

from eval.config import (
    apply_overrides,
    effective_config,
    estimate_cost_cny,
    load_prices,
    load_suite,
)
from eval.paths import PROJECT_ROOT, make_run_id, read_json, read_jsonl
from eval.store import Run, dataset_info, load_run


def filter_queries(queries: Sequence[dict[str, Any]], split: str | None) -> list[dict[str, Any]]:
    """test 口径自动带上 holdout（拒答题），dev 只用于扫描调参。"""
    if split in (None, "", "all"):
        return list(queries)
    if split == "test":
        return [row for row in queries if row.get("split") in ("test", "holdout")]
    return [row for row in queries if row.get("split") == split]


def sample_space(queries: Sequence[dict[str, Any]], limit: int | None) -> list[dict[str, Any]]:
    """等距抽样：保持文件顺序，同时覆盖各个类别（用于小样本冒烟）。"""
    if not limit or limit >= len(queries):
        return list(queries)
    step = len(queries) / limit
    return [queries[int(index * step)] for index in range(limit)]


def select_generation_queries(
    queries: Sequence[dict[str, Any]], limit: int | None
) -> list[dict[str, Any]]:
    """按类别配额抽取生成层题目：保证 unanswerable / injection / follow_up 不被 answerable 挤掉。"""
    if not limit or limit >= len(queries):
        return list(queries)

    groups: dict[str, list[dict[str, Any]]] = {}
    for row in queries:
        groups.setdefault(row.get("category") or "unknown", []).append(row)

    quota: dict[str, int] = {}
    for category, rows in groups.items():
        quota[category] = max(1, int(limit * len(rows) / len(queries)))
    while sum(quota.values()) > limit:
        largest = max(quota, key=lambda key: quota[key])
        if quota[largest] <= 1:
            break
        quota[largest] -= 1

    chosen: list[dict[str, Any]] = []
    for category, rows in groups.items():
        chosen.extend(rows[: quota[category]])
    used = {id(row) for row in chosen}
    leftovers = [row for rows in groups.values() for row in rows if id(row) not in used]
    for row in leftovers:
        if len(chosen) >= limit:
            break
        chosen.append(row)
    order = {id(row): index for index, row in enumerate(queries)}
    chosen.sort(key=lambda row: order.get(id(row), 0))
    return chosen


def _cost_block(generation: dict[str, Any] | None, rows: int) -> dict[str, Any]:
    usage = (generation or {}).get("usage") or {}
    input_tokens = int(usage.get("input_tokens") or 0)
    output_tokens = int(usage.get("output_tokens") or 0)
    total_cny = estimate_cost_cny(input_tokens, output_tokens)
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "avg_input_tokens": round(input_tokens / rows, 1) if rows else 0,
        "avg_output_tokens": round(output_tokens / rows, 1) if rows else 0,
        "cny": None if total_cny is None else round(total_cny, 4),
        "cny_per_1k_queries": (
            None if total_cny is None or not rows else round(total_cny / rows * 1000, 2)
        ),
        "prices_verified": bool(load_prices().get("verified")),
    }


async def _shutdown() -> None:
    """释放 Milvus 客户端与 Postgres 池，避免进程退出时被后台补连任务拖住。"""
    from db.milvus import client as milvus
    from db.postgres import connection

    try:
        await milvus.aclose()
    except Exception:
        pass
    try:
        await connection.close()
    except Exception:
        pass


async def run_cli(args: argparse.Namespace) -> int:
    from eval.generation import aggregate_generation, run_generation_cases
    from eval.judge import judge_rows
    from eval.observations import OBS_LIMIT, RERANK_POOL, collect_observations
    from eval.report import rebuild_index, write_run_reports
    from eval.retrieval import aggregate, evaluate_layer
    from eval.config import ensure_eval_backend, load_thresholds
    from eval.suggest import build_suggestions, llm_analyze

    suite_cfg = load_suite(args.suite)
    applied = apply_overrides(
        milvus_db=suite_cfg["milvus_db"], collection=suite_cfg["collection"]
    )
    await ensure_eval_backend()
    config = effective_config()

    queries_path = Path(suite_cfg["queries"])
    if not queries_path.is_file():
        raise SystemExit(f"评测集不存在：{queries_path}（先跑 prepare-rgb 或确认 golden 集路径）")
    all_queries = read_jsonl(queries_path)
    split = args.split or suite_cfg.get("split") or "test"
    wanted = filter_queries(all_queries, split)
    limit = args.max_queries or args.n
    wanted = sample_space(wanted, limit)
    if not wanted:
        raise SystemExit(f"split={split} 没有题目")

    layers = [
        item.strip()
        for item in (args.layers or ",".join(suite_cfg.get("layers") or [])).split(",")
        if item.strip()
    ]
    if "route" in layers and "generation" not in layers:
        layers.append("generation")
    mode = args.mode or suite_cfg.get("default_mode") or "auto"
    wanted_qids = [row["qid"] for row in wanted]

    run = (
        Run.open(args.run_id)
        if getattr(args, "run_id", None)
        else Run(
            make_run_id(args.suite, args.label),
            suite=args.suite,
            label=args.label,
            kind="eval",
            changes=args.changes,
        )
    )
    if getattr(args, "run_id", None):
        print(f"续跑已有 run：{run.run_id}（已完成的题会按 --resume 跳过）")
        run.meta.setdefault("started_at", "")
    run.meta.update(
        {
            "mode": mode,
            "layers": layers,
            "split": split,
            "n_queries": len(wanted),
            "dataset": dataset_info(all_queries),
            "effective_config": config,
            "applied_overrides": applied,
            "suite_config_file": f"eval/configs/{args.suite}.json",
        }
    )
    run.save_meta()
    print(f"\n== run {run.run_id} ==")
    print(f"suite={args.suite} split={split} 题目={len(wanted)} mode={mode} layers={layers}")
    print(f"注入参数：{applied}")

    metrics: dict[str, Any] = {
        "layers": layers,
        "dataset": {
            **dataset_info(all_queries),
            "filtered_n": len(wanted),
            "split": split,
            "suite": args.suite,
        },
        "config": config,
        "applied_overrides": applied,
        "retrieval": None,
        "generation": None,
        "perf": None,
        "cost": {},
        "notes": [],
    }

    try:
        # 1) 检索层 / 精排阈值层
        if {"retrieval", "rerank"} & set(layers):
            candidates = int(config.get("production_rerank_candidates") or 20)
            # 观测池/精排池至少覆盖生产候选数（候选从 .env 调大后仍能评测）
            obs_limit = max(OBS_LIMIT, candidates)
            rerank_pool = max(RERANK_POOL, candidates)
            observations, cache_key = await collect_observations(
                suite_cfg,
                all_queries,
                wanted=wanted,
                limit=obs_limit,
                rerank_pool=rerank_pool,
                concurrency=max(2, args.concurrency),
                refresh=args.refresh,
                offline=args.offline,
            )
            run.meta["observation_cache"] = cache_key
            rows = evaluate_layer(
                all_queries,
                observations,
                wanted_qids,
                top_n=int(config.get("top_n") or 5),
                threshold=float(config.get("score_threshold") or 0.0),
                production_candidates=candidates,
            )
            run.save_details_file("retrieval", rows)
            metrics["retrieval"] = aggregate(
                rows,
                top_n=int(config.get("top_n") or 5),
                threshold=float(config.get("score_threshold") or 0.0),
                production_candidates=candidates,
            )
            print(
                f"检索层：Hit@5={_fmt(metrics['retrieval']['retrieval'].get('hit@5'))}"
                f"，Recall@10={_fmt(metrics['retrieval']['retrieval'].get('recall@10'))}"
                f"，答案片段命中={_fmt(metrics['retrieval']['context'].get('answer_chunk_hit'))}"
                f"（生产候选 {candidates} 个）"
            )
        else:
            run.meta["notes"] = "未运行检索层"

        # 2) 生成层（路由 / 拒答 / 答案 / 注入）
        if "generation" in layers:
            gen_limit = args.n or suite_cfg.get("generation_limit")
            cases = select_generation_queries(wanted, gen_limit)
            existing = run.existing_qids("generation") if args.resume else set()
            await run_generation_cases(
                cases,
                prefix=f"eval-{run.run_id}",
                mode=mode,
                concurrency=max(1, args.concurrency),
                detail_path=run.detail_path("generation"),
                existing_qids=existing,
            )
            gen_rows = run.load_details("generation")
            # 只复核"规则判错且不是拒答"的样例，控制 judge 成本；可用 --no-judge 关闭
            judge_stats = None
            if getattr(args, "judge", True):
                judge_stats = await judge_rows(
                    gen_rows, all_queries, concurrency=max(2, args.concurrency)
                )
                run.save_details_file("generation", gen_rows)
            metrics["judge"] = judge_stats
            metrics["generation"] = aggregate_generation(gen_rows)
            # RGB 没有人工路由标注（全部强制检索），路由指标无意义，置空避免误读
            if not suite_cfg.get("has_route_labels"):
                metrics["generation"]["routing"] = None
            metrics["cost"] = _cost_block(metrics["generation"], len(gen_rows))
            print(
                "生成层：路由准确率={routing}，拒答准确率={refusal}，答案正确率={answer}".format(
                    routing=_fmt((metrics["generation"].get("routing") or {}).get("accuracy")),
                    refusal=_fmt((metrics["generation"].get("refusal") or {}).get("accuracy")),
                    answer=_fmt((metrics["generation"].get("answer") or {}).get("correct_rate")),
                )
            )
        else:
            metrics["cost"] = _cost_block(None, 0)

        run.save_metrics(metrics)
        run.save_meta()
    except Exception as exc:
        # 失败也要留下可诊断的 run 目录（meta 已落盘）
        run.meta["error"] = f"{type(exc).__name__}: {exc}"
        run.save_meta()
        await _shutdown()
        raise
    finally:
        await _shutdown()

    run.finish()
    meta = load_run(run.run_id)
    artifacts = write_run_reports(meta, metrics, with_badcases=not args.no_badcases)
    run.meta["artifacts"] = {**run.meta.get("artifacts", {}), **artifacts}
    run.save_meta()

    if args.llm_analyze:
        suggestions = build_suggestions(metrics, load_thresholds(), config)
        await llm_analyze(metrics, suggestions, run.dir / "suggestions_llm.md")

    rebuild_index()
    print(f"\n产物：{run.dir}")
    for name in artifacts:
        print(f"  - {name}")
    print("下一步：查看 report.md / suggestions.md，决定是否实施优化后再跑一轮。")
    return 0


def _fmt(value: Any, digits: int = 1) -> str:
    return "n/a" if value is None else f"{float(value) * 100:.{digits}f}%"


async def judge_run(run_id: str, *, refresh: bool = False, concurrency: int = 6) -> int:
    """对已有 run 的生成明细补 judge（只复核规则判错的非拒答样例），并重算指标/报告。"""
    from eval.generation import aggregate_generation
    from eval.judge import judge_rows
    from eval.paths import read_jsonl
    from eval.report import rebuild_index, write_run_reports
    from eval.store import Run, load_run

    meta = load_run(run_id)
    suite_cfg = load_suite(meta["suite"])
    queries = read_jsonl(Path(suite_cfg["queries"]))
    run = Run.open(run_id)
    rows = run.load_details("generation")
    if not rows:
        raise SystemExit(f"run {run_id} 没有生成明细，无法 judge")

    stats = await judge_rows(rows, queries, concurrency=concurrency, refresh=refresh)
    run.save_details_file("generation", rows)

    metrics = run.load_metrics() or {}
    metrics["generation"] = aggregate_generation(rows)
    if not suite_cfg.get("has_route_labels"):
        metrics["generation"]["routing"] = None
    metrics["judge"] = stats
    run.save_metrics(metrics)

    fresh = load_run(run_id)
    write_run_reports(fresh, metrics)
    rebuild_index()
    answer = metrics["generation"].get("answer") or {}
    print(
        f"judge 完成：{run_id}；复核 {stats.get('n')} 题、翻案 {stats.get('flipped')} 题；"
        f"答案正确率 {_fmt(answer.get('rule_correct_rate'))} → {_fmt(answer.get('correct_rate'))}"
    )
    return 0


async def recalc_run(run_id: str, *, concurrency: int = 6) -> int:
    """按最新 holdout 口径重算已有 run：同步泄漏标记 → 重算指标 → 重渲染报告。

    只改评测数据（detail_*.jsonl / metrics.json / report），不重跑模型，不花 API。
    """
    from eval.generation import aggregate_generation
    from eval.paths import read_jsonl
    from eval.report import rebuild_index, write_run_reports
    from eval.retrieval import aggregate as aggregate_retrieval
    from eval.store import Run, load_run

    meta = load_run(run_id)
    suite_cfg = load_suite(meta["suite"])
    queries = read_jsonl(Path(suite_cfg["queries"]))
    leak_by_qid = {query["qid"]: bool(query.get("holdout_leak")) for query in queries}
    leaked_total = sum(leak_by_qid.values())
    run = Run.open(run_id)
    metrics = run.load_metrics() or {}

    gen_rows = run.load_details("generation")
    if gen_rows:
        for row in gen_rows:
            row["holdout_leak"] = leak_by_qid.get(row["qid"], False)
        run.save_details_file("generation", gen_rows)
        metrics["generation"] = aggregate_generation(gen_rows)
        if not suite_cfg.get("has_route_labels"):
            metrics["generation"]["routing"] = None

    ret_rows = run.load_details("retrieval")
    if ret_rows:
        for row in ret_rows:
            row["holdout_leak"] = leak_by_qid.get(row["qid"], False)
        run.save_details_file("retrieval", ret_rows)
        cfg = (metrics.get("retrieval") or {}).get("config") or {}
        metrics["retrieval"] = aggregate_retrieval(
            ret_rows,
            top_n=int(cfg.get("top_n") or suite_cfg.get("top_n") or 5),
            threshold=float(cfg.get("threshold") or suite_cfg.get("threshold") or 0.2),
            production_candidates=int(
                cfg.get("production_candidates") or suite_cfg.get("production_candidates") or 20
            ),
        )

    run.save_metrics(metrics)
    fresh = load_run(run_id)
    write_run_reports(fresh, metrics)
    rebuild_index()

    refusal = (metrics.get("generation") or {}).get("refusal") or {}
    retrieval_refusal = (metrics.get("retrieval") or {}).get("refusal") or {}
    print(
        f"recalc 完成：{run_id}（泄漏题 {leaked_total}）；"
        f"生成拒答 {_fmt(refusal.get('accuracy_raw'))} → {_fmt(refusal.get('accuracy'))}；"
        f"检索拒答 {_fmt(retrieval_refusal.get('retrieval_refusal_rate_raw'))} → "
        f"{_fmt(retrieval_refusal.get('retrieval_refusal_rate'))}"
    )
    return 0


async def recalc_all(*, concurrency: int = 6) -> int:
    """重算全部 eval run（性能 run 没有生成/检索明细，自动跳过）。"""
    from eval.store import list_runs

    count = 0
    for meta in list_runs():
        if meta.get("kind") != "eval":
            continue
        run_id = meta["run_id"]
        try:
            await recalc_run(run_id, concurrency=concurrency)
            count += 1
        except SystemExit:
            continue
        except Exception as exc:  # noqa: BLE001 —— 单个 run 失败不影响其它
            print(f"recalc 跳过 {run_id}：{type(exc).__name__}: {exc}")
    print(f"共重算 {count} 个 eval run")
    return 0
