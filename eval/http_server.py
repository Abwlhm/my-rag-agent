"""http_server.py —— 评测专用后端（独立进程 / 独立端口），给 `perf --transport http` 用。

它先把评测集合注入到 `db.milvus.client`，再启动与生产完全相同的 FastAPI app，
因此可以在不影响你 8000 端口服务、也不改 `.env` 的前提下，用真实 SSE 测带检索的首字延迟。
"""

from __future__ import annotations

import argparse
import sys


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    parser = argparse.ArgumentParser(description="评测专用后端（勿用于生产）")
    parser.add_argument("--port", type=int, default=8010)
    parser.add_argument("--suite", default=None, help="按 suite 配置注入评测集合")
    parser.add_argument("--collection", default=None)
    parser.add_argument("--db", default=None)
    parser.add_argument("--top-n", type=int, default=None)
    parser.add_argument("--threshold", type=float, default=None)
    args = parser.parse_args(argv)

    # 必须在 app 之前 import 项目模块：这样注入的是"已加载模块"的全局量
    from eval.config import apply_overrides, load_suite

    if args.suite:
        suite_cfg = load_suite(args.suite)
        applied = apply_overrides(
            milvus_db=args.db or suite_cfg["milvus_db"],
            collection=args.collection or suite_cfg["collection"],
            top_n=args.top_n,
            score_threshold=args.threshold,
        )
    else:
        applied = apply_overrides(
            milvus_db=args.db,
            collection=args.collection,
            top_n=args.top_n,
            score_threshold=args.threshold,
        )
    print(f"[eval-server] 注入参数：{applied}", flush=True)

    import uvicorn

    from backend_api.main import app

    # 在 lifespan 里切库/校验集合：uvicorn 的事件循环里完成，避免跨事件循环使用 Milvus 客户端
    from contextlib import asynccontextmanager

    from eval.config import ensure_eval_backend

    original_lifespan = app.router.lifespan_context

    @asynccontextmanager
    async def eval_lifespan(fastapi_app):
        count = await ensure_eval_backend()
        print(f"[eval-server] 评测集合就绪：{count} 个 chunk", flush=True)
        async with original_lifespan(fastapi_app):
            yield

    app.router.lifespan_context = eval_lifespan

    uvicorn.run(
        app,
        host="127.0.0.1",
        port=args.port,
        log_level="warning",
        loop="asyncio:SelectorEventLoop",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
