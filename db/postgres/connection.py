"""connection.py —— PostgreSQL 基础设施：连接池 + LangGraph checkpointer。

懒加载单例：`async with` 建 saver 只能写在 async 函数里，且 import 时事件循环可能未就绪，
故推迟到第一次真正使用时初始化。依赖方向单向：db 层绝不 import services / agent_core。

错误约定：连接超时（PoolTimeout）/ 连接失败（OperationalError）/ 池已关闭（PoolClosed）
统一翻译成 DatabaseUnavailableError；API 层再映射为 503 + 中文提示，
驱动原始堆栈只进日志，不再把 500 堆栈抛给前端。
"""

import asyncio
import os

import psycopg
from dotenv import load_dotenv
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool, PoolClosed, PoolTimeout

# 自己加载 .env：让本模块自包含，不依赖"调用方恰好先加载过环境变量"的副作用
load_dotenv(override=True)

# 进程内单例：连接池与 checkpointer 一起创建、一起释放，保持一致
_pool: AsyncConnectionPool | None = None
_checkpointer: AsyncPostgresSaver | None = None
# Python 3.10+ 的 Lock 不再绑定创建时的事件循环，模块级安全
_init_lock = asyncio.Lock()

# 这些异常都意味着"数据库暂时不可用"，而不是代码 bug，统一映射为 503
DB_OPERATIONAL_ERRORS = (PoolTimeout, PoolClosed, psycopg.OperationalError)


class DatabaseUnavailableError(RuntimeError):
    """数据库暂时不可用（服务未启动 / 连接超时 / 连接池已关闭）。"""


def db_error_message(exc: BaseException | None = None) -> str:
    """把驱动异常翻译成可直接展示给用户的中文提示。"""
    if isinstance(exc, DatabaseUnavailableError):
        return str(exc)
    if isinstance(exc, PoolTimeout):
        return "数据库连接超时：PostgreSQL 可能未启动或连接数已满，请检查数据库服务后重试。"
    if isinstance(exc, PoolClosed):
        return "数据库连接池已关闭：请重启后端服务后重试。"
    if isinstance(exc, psycopg.OperationalError):
        return "数据库连接失败：请确认 PostgreSQL 已启动，且 .env 中的 POSTGRESQL_DB_URL 配置正确。"
    return "数据库暂时不可用，请稍后重试。"


async def _safe_close(pool: AsyncConnectionPool) -> None:
    """初始化失败时兜底关池，别把半开的池挂在那里。"""
    try:
        await pool.close()
    except Exception:
        pass


async def get_checkpointer() -> AsyncPostgresSaver:
    """懒加载单例：首次调用建连接池 → setup() 幂等建表 → 返回 checkpointer。

    连接池绑定"第一次调用时"的事件循环：一个进程里不要多次 asyncio.run(...) 数据库操作；
    Windows 上 psycopg(异步) 还要求 SelectorEventLoop。
    """
    global _pool, _checkpointer
    if _checkpointer is not None:
        return _checkpointer

    async with _init_lock:
        if _checkpointer is None:
            db_url = os.getenv("POSTGRESQL_DB_URL")
            if not db_url:
                raise DatabaseUnavailableError("缺少 POSTGRESQL_DB_URL 环境变量（请检查 .env）")

            pool = AsyncConnectionPool(
                conninfo=db_url,
                open=False,  # 显式 open，出错好兜底
                max_size=10,
                kwargs={
                    # autocommit + dict_row 是 checkpointer 的硬性要求（官方 README）
                    "autocommit": True,
                    "row_factory": dict_row,
                    "prepare_threshold": 0,  # 禁用预处理语句，规避连接复用兼容问题
                },
            )
            try:
                await pool.open()
                checkpointer = AsyncPostgresSaver(pool)
                await checkpointer.setup()  # 幂等建表（checkpoints 等 4 张）
            except DB_OPERATIONAL_ERRORS as exc:
                await _safe_close(pool)
                raise DatabaseUnavailableError(db_error_message(exc)) from exc
            except Exception:
                await _safe_close(pool)
                raise

            # 全部成功后才落单例：半途失败保持"未初始化"，下次调用可重试
            _pool = pool
            _checkpointer = checkpointer

    assert _checkpointer is not None
    return _checkpointer


async def check_health() -> str:
    """只读探活：已建池就借池里的连接执行 SELECT 1，未建池则用一次性连接。

    刻意不建池、不建表、不切库：健康检查不应改变任何状态；
    如果池已存在但借不到连接（例如 PG 刚挂掉），这里会抛 PoolTimeout，
    正好能反映"后端当前确实用不了数据库"。
    """
    db_url = os.getenv("POSTGRESQL_DB_URL")
    if not db_url:
        raise DatabaseUnavailableError("缺少 POSTGRESQL_DB_URL 环境变量（请检查 .env）")

    try:
        if _pool is not None:
            async with _pool.connection() as conn:
                async with conn.cursor() as cur:
                    await cur.execute("SELECT 1")
                    await cur.fetchone()
            return "连接池正常"

        conn = await psycopg.AsyncConnection.connect(db_url, connect_timeout=3)
        try:
            async with conn.cursor() as cur:
                await cur.execute("SELECT 1")
                await cur.fetchone()
        finally:
            await conn.close()
        return "连接正常（尚未建立连接池）"
    except DB_OPERATIONAL_ERRORS as exc:
        raise DatabaseUnavailableError(db_error_message(exc)) from exc


async def _ensure_pool() -> AsyncConnectionPool:
    """确保连接池已建立后返回它。"""
    await get_checkpointer()
    assert _pool is not None
    return _pool


async def ensure_pool() -> AsyncConnectionPool:
    """公开版本：让 db 层其它模块复用同一个连接池。"""
    return await _ensure_pool()


async def close() -> None:
    """释放连接池并重置单例（可重复调用）。"""
    global _pool, _checkpointer
    if _pool is not None:
        await _pool.close()
    _pool = None
    _checkpointer = None
