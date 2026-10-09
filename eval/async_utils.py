"""async_utils.py —— 并发限流与网络重试（embedding / rerank / LLM 共用）。"""

from __future__ import annotations

import asyncio
import random
from typing import Awaitable, Callable, Sequence, TypeVar

T = TypeVar("T")


async def gather_limited(items: Sequence[Callable[[], Awaitable[T]]], limit: int) -> list[T]:
    """带并发上限的 gather：limit=1 相当于串行。"""
    semaphore = asyncio.Semaphore(max(1, limit))

    async def runner(factory: Callable[[], Awaitable[T]]) -> T:
        async with semaphore:
            return await factory()

    return list(await asyncio.gather(*(runner(factory) for factory in items)))


async def retry_async(
    factory: Callable[[], Awaitable[T]],
    *,
    attempts: int = 3,
    base_delay: float = 1.0,
    label: str = "",
) -> T:
    """指数退避 + 抖动重试；最后一次仍失败则抛出原异常。"""
    last_error: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            return await factory()
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 —— 远端 API 异常类型不稳定，统一兜住重试
            last_error = exc
            if attempt >= attempts:
                break
            delay = base_delay * (2 ** (attempt - 1)) + random.uniform(0, 0.5)
            print(f"  [retry] {label or 'task'} 第 {attempt} 次失败：{type(exc).__name__}: {exc}；{delay:.1f}s 后重试")
            await asyncio.sleep(delay)
    assert last_error is not None
    raise last_error
