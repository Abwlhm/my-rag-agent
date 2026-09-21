"""connection.py —— PostgreSQL 基础设施：连接池 + LangGraph checkpointer

职责边界（db 层只解决"数据放哪、怎么存取"，不含任何业务逻辑）：
- 本模块只依赖 langgraph / psycopg / dotenv，**绝不 import 上层的
  services / agent_core / rag_component**，保证依赖方向单向：
  backend_api → {agent_core, services} → db → PostgreSQL；
- "对话历史转前端格式""图怎么跑"等属于业务，放在 agent_core 里。

按职责拆分后的邻居（本模块只管"连接与 checkpointer"）：
    sessions.py    会话（thread）维度的查询与删除（读 checkpoints 表）
    documents.py   文档台账表（documents）的增删改查

对外接口（全部 async）：
    get_checkpointer()  取得懒加载的 AsyncPostgresSaver（首次调用完成建池 + 幂等建表）
    ensure_pool()       让本包其它模块复用同一个连接池
    close()             释放连接池（FastAPI shutdown / 脚本收尾调用）

为什么用"懒加载单例"而不是模块级直接初始化：
1) `async with` 建 saver 只能写在 async 函数里，放模块级直接是语法错误；
2) import 本模块时（如被 FastAPI 启动流程导入）事件循环可能还没起来，
   也还没到真正要用数据库的时候。所以推迟到"第一次真正要用"再初始化。
"""

import asyncio
import os

from dotenv import load_dotenv
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

# 自己加载 .env：让本模块自包含，不依赖"调用方恰好先加载过环境变量"的副作用
load_dotenv(override=True)

# 进程内单例：连接池与 checkpointer 一起创建、一起释放，保持一致
_pool: AsyncConnectionPool | None = None
_checkpointer: AsyncPostgresSaver | None = None
# Python 3.10+ 的 Lock 不再绑定创建时的事件循环，模块级安全
_init_lock = asyncio.Lock()


async def get_checkpointer() -> AsyncPostgresSaver:
    """懒加载单例：首次调用建连接池 → setup() 幂等建表 → 返回 checkpointer。

    注意：连接池会绑定到"第一次调用时"的事件循环。一个进程里不要多次
    asyncio.run(...) 数据库相关操作——测试脚本请放在同一个协程里跑完。
    Windows 上 psycopg(异步) 还要求 SelectorEventLoop（见项目内各主脚本）。
    """
    global _pool, _checkpointer
    if _checkpointer is not None:
        return _checkpointer

    async with _init_lock:
        if _checkpointer is None:
            db_url = os.getenv("POSTGRESQL_DB_URL")
            if not db_url:
                raise RuntimeError("缺少 POSTGRESQL_DB_URL 环境变量（请检查 .env）")

            pool = AsyncConnectionPool(
                conninfo=db_url,
                open=False,  # 不在构造时立刻开池：显式 open，出错也好兜底
                max_size=10,
                kwargs={
                    # autocommit=True 与 row_factory=dict_row 是 checkpointer 的硬性要求
                    # （官方 README：否则 setup() 建表不落库 / 读取时报 TypeError）
                    "autocommit": True,
                    "row_factory": dict_row,
                    # 官方示例配置：禁用预处理语句，规避连接复用时的兼容问题
                    "prepare_threshold": 0,
                },
            )
            await pool.open()
            try:
                checkpointer = AsyncPostgresSaver(pool)
                # 幂等：首次运行自动创建 4 张表
                # checkpoints / checkpoint_writes / checkpoint_blobs / checkpoint_migrations
                await checkpointer.setup()
            except Exception:
                await pool.close()  # 初始化失败别把池悬着
                raise

            # 全部成功后才落单例：半途失败时保持"未初始化"，下次调用还能重试
            _pool = pool
            _checkpointer = checkpointer

    assert _checkpointer is not None  # 上面已保证初始化完成
    return _checkpointer


async def _ensure_pool() -> AsyncConnectionPool:
    """确保连接池已建立后返回它（供本模块里要直接执行 SQL 的函数使用）。"""
    await get_checkpointer()  # 首次调用会完成建池 + 建表（幂等）
    assert _pool is not None
    return _pool


async def ensure_pool() -> AsyncConnectionPool:
    """公开版本：让 db 层其它模块（documents.py 的台账表、sessions.py 的会话查询）
    复用同一个连接池。

    单独包一层而不是把 _ensure_pool 改名，是为了不动本模块内部已有的调用点。
    """
    return await _ensure_pool()


async def close() -> None:
    """释放连接池并重置单例（FastAPI shutdown / 脚本收尾调用），可重复调用。"""
    global _pool, _checkpointer
    if _pool is not None:
        await _pool.close()
    _pool = None
    _checkpointer = None
