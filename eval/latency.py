"""latency.py —— 性能评测（服务端进程内阶段计时 / 冷启动 / 并发 / HTTP SSE）。

主口径：进程内跑生产图，用 `updates` 节点边界拆阶段、`messages` 首条算 TTFT，
比 HTTP 少一层网络但能精确归因；HTTP 口径用于交叉验证真实 SSE 首字延迟。
"""

from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path
from typing import Any, Sequence

from eval.async_utils import gather_limited
from eval.metrics import bootstrap_ci, percentile
from eval.paths import PROJECT_ROOT

STAGE_NAMES = ("condense", "route", "retrieve", "rerank", "assemble", "llm_ttft", "generate")


def _stats(values: Sequence[float]) -> dict[str, Any]:
    if not values:
        return {"n": 0, "mean": None, "p50": None, "p90": None, "p95": None, "p99": None, "ci95": [None, None]}
    low, high = bootstrap_ci(values, kind="p95")
    return {
        "n": len(values),
        "mean": round(sum(values) / len(values), 1),
        "p50": percentile(values, 50),
        "p90": percentile(values, 90),
        "p95": percentile(values, 95),
        "p99": percentile(values, 99),
        "ci95": [None if low is None else round(low, 1), None if high is None else round(high, 1)],
    }


def aggregate_latency(records: Sequence[dict[str, Any]], *, wall_seconds: float) -> dict[str, Any]:
    ok = [record for record in records if not record.get("error")]
    ttft = [record["ttft_ms"] for record in ok if record.get("ttft_ms") is not None]
    total = [record["total_ms"] for record in ok if record.get("total_ms") is not None]
    stages: dict[str, dict[str, Any]] = {}
    for stage in STAGE_NAMES:
        values = [
            record.get("stages", {}).get(stage)
            for record in ok
            if record.get("stages", {}).get(stage) is not None
        ]
        stages[stage] = {
            "n": len(values),
            "p50_ms": percentile(values, 50),
            "p95_ms": percentile(values, 95),
        }
    path_counts: dict[str, int] = {}
    for record in ok:
        path = record.get("path") or "unknown"
        path_counts[path] = path_counts.get(path, 0) + 1
    return {
        "counts": {"total": len(records), "ok": len(ok), "errors": len(records) - len(ok)},
        "wall_seconds": round(wall_seconds, 2),
        "rps": round(len(ok) / wall_seconds, 2) if wall_seconds else None,
        "ttft": _stats(ttft),
        "total": _stats(total),
        "stages": stages,
        "tail": {
            "over_3s": sum(1 for value in ttft if value > 3000),
            "over_10s": sum(1 for value in ttft if value > 10000),
            "max_ms": max(ttft) if ttft else None,
        },
        "path_counts": path_counts,
        "errors": [record for record in records if record.get("error")][:10],
    }


async def _graph_request(
    graph: Any,
    *,
    case: dict[str, Any],
    mode: str,
    thread_id: str,
) -> dict[str, Any]:
    from eval.generation import _stream_once

    result = await _stream_once(graph, thread_id=thread_id, query=case["query"], mode=mode)
    return {
        "qid": case["qid"],
        "ttft_ms": result.get("ttft_ms"),
        "total_ms": result.get("total_ms"),
        "stages": result.get("stages") or {},
        "path": result.get("path"),
        "usage": result.get("usage"),
        "answer_chars": len(result.get("answer") or ""),
        "error": result.get("error"),
    }


async def perf_graph(
    cases: Sequence[dict[str, Any]],
    *,
    mode: str,
    concurrency: int,
    warmup: int,
    cold_start: bool,
    run_id: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    from agent_core.rag_agent import get_graph
    from db.postgres import sessions

    init_started = time.perf_counter()
    graph = await get_graph()
    graph_init_ms = round((time.perf_counter() - init_started) * 1000, 1)

    cold: dict[str, Any] | None = None
    if cold_start and cases:
        first = await _graph_request(
            graph, case=cases[0], mode=mode, thread_id=f"eval-{run_id}-cold"
        )
        cold = {
            "graph_init_ms": graph_init_ms,
            "ttft_ms": first.get("ttft_ms"),
            "total_ms": first.get("total_ms"),
        }
        # 冷启动那一问也已经写进历史，用独立 thread 不影响后续

    for index in range(min(warmup, len(cases))):
        case = cases[index]
        thread_id = f"eval-{run_id}-warm{index}"
        try:
            await _graph_request(graph, case=case, mode=mode, thread_id=thread_id)
        except Exception:
            pass
        finally:
            try:
                await sessions.delete_thread(thread_id)
            except Exception:
                pass

    async def one(index: int) -> dict[str, Any]:
        case = cases[index % len(cases)]
        thread_id = f"eval-{run_id}-perf{index}"
        try:
            return await _graph_request(graph, case=case, mode=mode, thread_id=thread_id)
        except Exception as exc:  # noqa: BLE001
            return {"qid": case["qid"], "error": f"{type(exc).__name__}: {exc}", "stages": {}}
        finally:
            try:
                await sessions.delete_thread(thread_id)
            except Exception:
                pass

    started = time.perf_counter()
    records = await gather_limited([lambda index=index: one(index) for index in range(len(cases))], concurrency)
    wall = time.perf_counter() - started
    aggregate = aggregate_latency(records, wall_seconds=wall)
    aggregate["transport"] = "graph"
    aggregate["graph_init_ms"] = graph_init_ms
    aggregate["cold_start"] = cold
    return records, aggregate


async def _http_request(client, url: str, case: dict[str, Any], mode: str) -> dict[str, Any]:
    started = time.perf_counter()
    first_at: float | None = None
    chars = 0
    error: str | None = None
    try:
        async with client.stream(
            "POST",
            f"{url.rstrip('/')}/api/chat/stream",
            json={"query": case["query"], "mode": mode},
        ) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                if not line.startswith("data: "):
                    continue
                payload = json.loads(line[6:])
                if payload.get("type") == "content":
                    if first_at is None:
                        first_at = time.perf_counter() - started
                    chars += len(payload.get("text") or "")
                elif payload.get("type") == "error":
                    error = payload.get("message")
                    break
                elif payload.get("type") == "done":
                    break
    except Exception as exc:  # noqa: BLE001
        error = f"{type(exc).__name__}: {exc}"
    total = time.perf_counter() - started
    return {
        "qid": case["qid"],
        "ttft_ms": None if first_at is None else round(first_at * 1000, 1),
        "total_ms": round(total * 1000, 1),
        "stages": {},
        "path": "http",
        "answer_chars": chars,
        "error": error,
    }


async def _wait_ready(url: str, process, log_path: Path, timeout: float = 40.0) -> None:
    import httpx

    deadline = time.perf_counter() + timeout
    async with httpx.AsyncClient(timeout=2.0) as client:
        while time.perf_counter() < deadline:
            if process.returncode is not None:
                tail = ""
                if log_path.is_file():
                    tail = log_path.read_text(encoding="utf-8", errors="replace")[-800:]
                raise RuntimeError(f"评测后端提前退出（code={process.returncode}）：\n{tail}")
            try:
                response = await client.get(f"{url.rstrip('/')}/api/sessions")
                if response.status_code == 200:
                    return
            except Exception:
                pass
            await asyncio.sleep(0.5)
    raise TimeoutError(f"评测后端在 {timeout:.0f}s 内没有就绪：{url}")


async def perf_http(
    cases: Sequence[dict[str, Any]],
    *,
    url: str,
    mode: str,
    concurrency: int,
    warmup: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    import httpx

    async with httpx.AsyncClient(timeout=180.0) as client:
        for index in range(min(warmup, len(cases))):
            await _http_request(client, url, cases[index], mode)

        async def one(index: int) -> dict[str, Any]:
            return await _http_request(client, url, cases[index % len(cases)], mode)

        started = time.perf_counter()
        records = await gather_limited([lambda index=index: one(index) for index in range(len(cases))], concurrency)
        wall = time.perf_counter() - started
    aggregate = aggregate_latency(records, wall_seconds=wall)
    aggregate["transport"] = "http"
    aggregate["url"] = url
    return records, aggregate


async def _start_shim(suite: str, port: int, log_path: Path):
    """用同步 Popen 拉起评测后端：SelectorEventLoop 不支持 asyncio 子进程。"""
    import subprocess

    log_fp = log_path.open("wb")
    process = subprocess.Popen(
        [
            sys.executable,
            "-X",
            "utf8",
            "-m",
            "eval.http_server",
            "--port",
            str(port),
            "--suite",
            suite,
        ],
        cwd=str(PROJECT_ROOT),
        stdout=log_fp,
        stderr=subprocess.STDOUT,
    )
    return process, log_fp


async def _stop_shim(process, log_fp) -> None:
    if process.poll() is None:
        process.terminate()
        try:
            await asyncio.to_thread(process.wait, 8)
        except Exception:
            process.kill()
            await asyncio.to_thread(process.wait, 5)
    try:
        log_fp.close()
    except Exception:
        pass


async def perf_cli(args) -> int:
    from eval.config import apply_overrides, effective_config, ensure_eval_backend, load_suite
    from eval.paths import read_jsonl
    from eval.report import rebuild_index, write_run_reports
    from eval.store import Run, dataset_info, load_run

    suite_cfg = load_suite(args.suite)
    applied = apply_overrides(milvus_db=suite_cfg["milvus_db"], collection=suite_cfg["collection"])
    await ensure_eval_backend()
    config = effective_config()
    all_queries = read_jsonl(Path(suite_cfg["queries"]))
    split = suite_cfg.get("split") or "test"
    from eval.runner import filter_queries

    wanted = [row for row in filter_queries(all_queries, split) if row.get("category") != "injection"]
    total = args.n or suite_cfg.get("perf_limit") or 100
    step = max(1, len(wanted) // max(1, total)) if wanted else 1
    sample = [wanted[index] for index in range(0, len(wanted), step)][:total]
    # 请求数按 n 计算（题不够就循环复用），否则 P95 的样本量不足
    cases = [sample[index % len(sample)] for index in range(total)] if sample else []
    if not cases:
        raise SystemExit("没有可用于压测的题目")
    mode = args.mode or suite_cfg.get("default_mode") or "auto"

    run = Run(f"{time.strftime('%Y%m%d-%H%M%S')}_{args.suite}_{args.label}", suite=args.suite, label=args.label, kind="perf")
    run.meta.update(
        {
            "mode": mode,
            "layers": ["perf"],
            "split": split,
            "n_queries": len(cases),
            "concurrency": args.concurrency,
            "transport": args.transport,
            "dataset": dataset_info(all_queries),
            "effective_config": config,
            "applied_overrides": applied,
        }
    )
    run.save_meta()
    print(f"\n== perf {run.run_id} ==")
    print(f"transport={args.transport} n={len(cases)} concurrency={args.concurrency} warmup={args.warmup} mode={mode}")

    shim_process = None
    shim_log = None
    shim_log_fp = None
    url = args.url
    try:
        if args.transport == "http":
            if not url:
                url = f"http://127.0.0.1:{args.port}"
                shim_log = run.dir / "http_server.log"
                shim_process, log_fp = await _start_shim(args.suite, args.port, shim_log)
                print(f"已启动评测专用后端：{url}（日志 {shim_log.name}）")
                await _wait_ready(url, shim_process, shim_log)
                shim_log_fp = log_fp
            records, aggregate = await perf_http(
                cases, url=url, mode=mode, concurrency=args.concurrency, warmup=args.warmup
            )
        else:
            records, aggregate = await perf_graph(
                cases,
                mode=mode,
                concurrency=args.concurrency,
                warmup=args.warmup,
                cold_start=args.cold_start,
                run_id=run.run_id,
            )
        run.save_details_file("perf", records)
        metrics = {
            "layers": ["perf"],
            "dataset": {**dataset_info(all_queries), "filtered_n": len(cases), "split": split, "suite": args.suite},
            "config": config,
            "applied_overrides": applied,
            "retrieval": None,
            "generation": None,
            "perf": aggregate,
            "cost": {"input_tokens": 0, "output_tokens": 0},
            "notes": [f"transport={args.transport}", f"mode={mode}"],
        }
        run.save_metrics(metrics)
        run.finish()
    finally:
        if shim_process is not None:
            await _stop_shim(shim_process, shim_log_fp)
    meta = load_run(run.run_id)
    artifacts = write_run_reports(meta, metrics, with_badcases=False)
    run.meta["artifacts"] = {**run.meta.get("artifacts", {}), **artifacts}
    run.save_meta()
    rebuild_index()
    t = aggregate.get("ttft") or {}
    print(
        f"\nTTFT P50={t.get('p50')}ms P95={t.get('p95')}ms；"
        f"Total P95={(aggregate.get('total') or {}).get('p95')}ms；"
        f"成功 {aggregate['counts']['ok']}/{aggregate['counts']['total']}"
    )
    print(f"产物：{run.dir}")
    return 0
