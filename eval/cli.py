"""cli.py —— 评测统一入口：`python -X utf8 -m eval.cli <子命令> [参数]`。

所有异步子命令都用 SelectorEventLoop（Windows 上 psycopg 异步的硬性要求）。
"""

from __future__ import annotations

import argparse
import asyncio
import sys


def _configure_stdio() -> None:
    """本机 stdout 是 cp950，直接 print 简体中文会 UnicodeEncodeError；统一改 UTF-8。"""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def _run_async(coro_factory) -> int:
    asyncio.run(coro_factory(), loop_factory=asyncio.SelectorEventLoop)
    return 0


# ---------- 各子命令入口（延迟 import，避免 selftest 也去加载项目模块） ----------

def cmd_selftest(args: argparse.Namespace) -> int:
    from eval.selftest import run_selftest

    return run_selftest()


def cmd_prepare_rgb(args: argparse.Namespace) -> int:
    from eval.datasets.rgb import prepare_rgb

    return prepare_rgb(
        seed=args.seed,
        dev=args.dev,
        test=args.test,
        holdout=args.holdout,
        dry_run=args.dry_run,
        force=args.force,
        url=args.url,
        download=not args.no_download,
    )


def cmd_build_corpus(args: argparse.Namespace) -> int:
    from eval.corpus import build_corpus_cli

    return _run_async(
        lambda: build_corpus_cli(
            args.suite,
            force=args.force,
            embed_batch=args.embed_batch,
            upsert_batch=args.upsert_batch,
            concurrency=args.concurrency,
        )
    )


def cmd_run(args: argparse.Namespace) -> int:
    from eval.runner import run_cli

    return _run_async(lambda: run_cli(args))


def cmd_judge(args: argparse.Namespace) -> int:
    from eval.runner import judge_run

    return _run_async(
        lambda: judge_run(args.run, refresh=args.refresh, concurrency=args.concurrency)
    )


def cmd_perf(args: argparse.Namespace) -> int:
    from eval.latency import perf_cli

    return _run_async(lambda: perf_cli(args))


def cmd_sweep(args: argparse.Namespace) -> int:
    from eval.retrieval import sweep_cli

    return _run_async(lambda: sweep_cli(args))


def cmd_golden(args: argparse.Namespace) -> int:
    from eval.datasets.golden import golden_cli

    return golden_cli(args)


def cmd_audit_holdout(args: argparse.Namespace) -> int:
    from eval.datasets.holdout import audit_holdout

    if args.suite != "rgb_zh":
        raise SystemExit("holdout 泄漏审计只适用于 rgb_zh（golden 集没有 holdout）")

    async def run():
        from eval.datasets.holdout import audit_holdout as audit

        await audit(
            refresh=args.refresh,
            no_judge=args.no_judge,
            concurrency=args.concurrency,
        )
        return 0

    return _run_async(run)


def cmd_recalc(args: argparse.Namespace) -> int:
    from eval.runner import recalc_all, recalc_run

    if args.all:
        return _run_async(lambda: recalc_all(concurrency=args.concurrency))
    if not args.run:
        raise SystemExit("需要 --run <run_id> 或 --all")
    return _run_async(lambda: recalc_run(args.run, concurrency=args.concurrency))


def cmd_compare(args: argparse.Namespace) -> int:
    from eval.compare import compare_cli

    return compare_cli(args)


def cmd_index(args: argparse.Namespace) -> int:
    from eval.report import rebuild_index

    return rebuild_index()


def cmd_report(args: argparse.Namespace) -> int:
    from eval.report import rerender_run

    return rerender_run(args.run)


def cmd_clean(args: argparse.Namespace) -> int:
    from eval.corpus import clean_cli

    return _run_async(lambda: clean_cli(args))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -X utf8 -m eval.cli",
        description="RAG 项目评测工具（检索/拒答/路由/性能/成本）",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("selftest", help="纯函数自检（不联网）")
    p.set_defaults(func=cmd_selftest)

    p = sub.add_parser("prepare-rgb", help="下载并构造 RGB-zh 评测集（dev/test/holdout）")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dev", type=int, default=60)
    p.add_argument("--test", type=int, default=140)
    p.add_argument("--holdout", type=int, default=100, help="无答案 holdout 题数")
    p.add_argument("--dry-run", action="store_true", help="只打印统计，不写 prepared 文件")
    p.add_argument("--force", action="store_true", help="已存在时重新生成")
    p.add_argument("--url", default=None, help="覆盖下载地址（镜像）")
    p.add_argument("--no-download", action="store_true", help="禁止下载，只用本地 raw 文件")
    p.set_defaults(func=cmd_prepare_rgb)

    p = sub.add_parser("build-corpus", help="把评测语料切分/向量化并写入隔离集合")
    p.add_argument("--suite", required=True, choices=["rgb_zh", "golden"])
    p.add_argument("--force", action="store_true", help="集合已存在时先删再建")
    p.add_argument("--embed-batch", type=int, default=32)
    p.add_argument("--upsert-batch", type=int, default=500)
    p.add_argument("--concurrency", type=int, default=4)
    p.set_defaults(func=cmd_build_corpus)

    p = sub.add_parser("run", help="跑一次评测（检索/精排/生成/路由）")
    p.add_argument("--suite", required=True, choices=["rgb_zh", "golden"])
    p.add_argument(
        "--layers",
        default=None,
        help="逗号分隔：retrieval,rerank,generation,route（默认取 suite 配置）",
    )
    p.add_argument("--label", default="baseline")
    p.add_argument("--changes", default="", help="本轮改了什么（写进迭代记录）")
    p.add_argument("--split", default=None, help="test/dev/holdout/all")
    p.add_argument("--n", type=int, default=None, help="限制题目数")
    p.add_argument("--mode", default=None, choices=["auto", "retrieve", "direct"])
    p.add_argument("--refresh", action="store_true", help="强制重新抓取检索观测")
    p.add_argument("--offline", action="store_true", help="只用观测缓存，不发检索请求")
    p.add_argument("--max-queries", type=int, default=None)
    p.add_argument("--concurrency", type=int, default=3)
    p.add_argument("--no-badcases", action="store_true")
    p.add_argument(
        "--judge",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="对规则判错的非拒答样例做 LLM 复核（默认开；--no-judge 关闭，几乎零成本）",
    )
    p.add_argument("--llm-analyze", action="store_true", help="额外生成 LLM 版建议（需 API）")
    p.add_argument("--resume", action="store_true", help="跳过已完成 qid（配合 --run-id 断点续跑）")
    p.add_argument("--run-id", default=None, help="续跑/覆盖指定 run 目录（默认每次新建）")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("perf", help="性能评测（图内阶段 / HTTP）")
    p.add_argument("--suite", required=True, choices=["rgb_zh", "golden"])
    p.add_argument("--n", type=int, default=None)
    p.add_argument("--concurrency", type=int, default=1)
    p.add_argument("--transport", default="graph", choices=["graph", "http"])
    p.add_argument("--port", type=int, default=8010)
    p.add_argument("--url", default=None, help="HTTP 模式外部服务地址（默认自动拉起 8010 shim）")
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--label", default="perf-baseline")
    p.add_argument("--mode", default=None, choices=["auto", "retrieve", "direct"])
    p.add_argument("--cold-start", action="store_true", help="额外记录冷启动首字延迟")
    p.set_defaults(func=cmd_perf)

    p = sub.add_parser("sweep", help="top_n × 阈值扫描（走观测缓存，零额外检索 API）")
    p.add_argument("--suite", required=True, choices=["rgb_zh", "golden"])
    p.add_argument("--split", default=None, help="dev/test/all；默认 rgb 用 dev、golden 用 test")
    p.add_argument("--top-n", default=None, help="逗号分隔候选值，如 3,5,8,10")
    p.add_argument("--thresholds", default=None, help="逗号分隔阈值，如 0,0.1,0.2,0.3")
    p.add_argument(
        "--candidates",
        default=None,
        help="逗号分隔的生产候选 chunk 数，如 10,20,30（模拟改代码后的收益，不会真的改代码）",
    )
    p.add_argument("--label", default="sweep")
    p.set_defaults(func=cmd_sweep)

    p = sub.add_parser("golden", help="自建集：校验 / 统计 / 草稿生成")
    p.add_argument("--action", required=True, choices=["validate", "stats", "draft"])
    p.add_argument(
        "--file",
        default="eval/data/synthetic/golden_v1.jsonl",
        help="golden 集路径（相对项目根目录）",
    )
    p.add_argument("--docs-dir", default="eval/data/synthetic/docs")
    p.add_argument("--n-docs", type=int, default=3, help="draft 模式每篇文档生成的候选数")
    p.set_defaults(func=cmd_golden)

    p = sub.add_parser("judge", help="对已有 run 的失败样例补 LLM 复核（只复核规则判错的非拒答样例）")
    p.add_argument("--run", required=True)
    p.add_argument("--refresh", action="store_true", help="强制重新判定已复核过的样例")
    p.add_argument("--concurrency", type=int, default=6)
    p.set_defaults(func=cmd_judge)

    p = sub.add_parser("audit-holdout", help="审计 RGB holdout 的语料泄漏（规则初筛 + LLM 证据复核）")
    p.add_argument("--suite", default="rgb_zh", choices=["rgb_zh"])
    p.add_argument("--refresh", action="store_true", help="重新执行规则初筛与 LLM 复核")
    p.add_argument("--no-judge", action="store_true", help="只做规则初筛（不调用 LLM，结果偏保守）")
    p.add_argument("--concurrency", type=int, default=6)
    p.set_defaults(func=cmd_audit_holdout)

    p = sub.add_parser("recalc", help="按最新 holdout 口径重算已有 run 的指标并重渲染")
    p.add_argument("--run", default=None)
    p.add_argument("--all", action="store_true", help="重算全部 eval run")
    p.add_argument("--concurrency", type=int, default=6)
    p.set_defaults(func=cmd_recalc)

    p = sub.add_parser("compare", help="对比多个 run，生成 delta 表")
    p.add_argument("--runs", required=True, help="逗号分隔的 run_id，按先后顺序")
    p.add_argument("--out", default=None, help="输出 markdown 路径（默认 eval/runs/COMPARE.md）")
    p.set_defaults(func=cmd_compare)

    p = sub.add_parser("index", help="重建 runs/INDEX.md 与 ITERATIONS.md")
    p.set_defaults(func=cmd_index)

    p = sub.add_parser("report", help="按当前规则重新渲染某个 run 的报告")
    p.add_argument("--run", required=True)
    p.set_defaults(func=cmd_report)

    p = sub.add_parser("clean", help="清理评测集合 / 评测会话")
    p.add_argument("--suite", choices=["rgb_zh", "golden"])
    p.add_argument("--collection", action="store_true", help="删除该 suite 的评测集合")
    p.add_argument("--threads", action="store_true", help="删除 eval- 前缀的评测会话")
    p.add_argument("--run", default=None, help="只清理某个 run 的会话")
    p.set_defaults(func=cmd_clean)

    return parser


def main(argv: list[str] | None = None) -> int:
    _configure_stdio()
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
