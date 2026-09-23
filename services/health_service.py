"""health_service.py —— 依赖健康检查（供后端 /healthz 与前端启动探活使用）。

探测原则：只读、无副作用、单项 3 秒超时，避免前端启动被一个挂掉的依赖卡住。
PostgreSQL 用 SELECT 1 探活，Milvus 只列数据库；两者都不创建表/集合/数据。
"""

import asyncio
import time
from datetime import datetime

from db.milvus import client as milvus_client
from db.postgres import connection

# 单个依赖的最长检查时间：超过就判定不可用，把结果尽快返回给前端
CHECK_TIMEOUT_SECONDS = 3.0

CHECK_LABELS = {
    "postgres": "PostgreSQL（会话 / 文档台账）",
    "milvus": "Milvus（向量检索）",
}


async def _check(name: str, probe) -> dict:
    started = time.perf_counter()
    try:
        detail = await asyncio.wait_for(probe(), timeout=CHECK_TIMEOUT_SECONDS)
        elapsed = round((time.perf_counter() - started) * 1000, 1)
        return {"ok": True, "latency_ms": elapsed, "message": "正常", "detail": detail}
    except asyncio.TimeoutError:
        elapsed = round((time.perf_counter() - started) * 1000, 1)
        return {
            "ok": False,
            "latency_ms": elapsed,
            "message": f"{name} 检查超时（>{CHECK_TIMEOUT_SECONDS:.0f} 秒），请确认服务已启动。",
            "detail": None,
        }
    except Exception as exc:  # noqa: BLE001 —— 任何依赖异常都要转成健康状态，而不是让 /healthz 500
        elapsed = round((time.perf_counter() - started) * 1000, 1)
        return {"ok": False, "latency_ms": elapsed, "message": f"{name}：{exc}", "detail": None}


async def check_dependencies() -> dict:
    """并发探 PG 与 Milvus，返回可直接序列化成 JSON 的健康报告。"""
    postgres, milvus = await asyncio.gather(
        _check("PostgreSQL", connection.check_health),
        _check("Milvus", milvus_client.check_health),
    )
    checks = {"postgres": postgres, "milvus": milvus}
    status = "ok" if all(item["ok"] for item in checks.values()) else "degraded"
    return {
        "status": status,
        "checks": checks,
        "labels": CHECK_LABELS,
        "checked_at": datetime.now().isoformat(timespec="seconds"),
    }
