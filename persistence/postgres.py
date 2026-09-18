"""postgres.py —— PostgreSQL 基础设施：连接池 + LangGraph checkpointer + 会话表操作

职责边界（persistence 层只解决"数据放哪、怎么存取"，不含任何业务逻辑）：
- 本模块只依赖 langgraph / psycopg / dotenv，**绝不 import agent_core 下任何模块**，
  保证依赖方向单向：backend_api → agent_core → persistence → PostgreSQL；
- "对话历史转前端格式""图怎么跑"等属于业务，放在 agent_core 里。

对外接口（全部 async）：
    get_checkpointer()  取得懒加载的 AsyncPostgresSaver（首次调用完成建池 + 幂等建表）
    list_threads()      列出现有会话（原生 SQL 读 checkpoints 表）
    delete_thread()     删除某个会话的全部持久化数据（幂等）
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


async def list_threads() -> list[dict]:
    """列出所有会话线程（供 Web 端左侧"历史会话"列表使用）。

    设计说明：
    - 不新建表，直接读 checkpointer 的 checkpoints 表（会话数据的真实来源）；
    - 一个会话每轮问答会写入多条 checkpoint，这里按 thread_id 聚合，
      取最新一条的 ts 作为"最近活跃时间"（checkpoint 是 JSONB 列，
      其中 'ts' 字段是写入该快照时的 ISO8601 时间）；
    - 只统计根命名空间（checkpoint_ns = ''），过滤掉子图/内部任务的快照；
    - 排序 = 最近活跃倒序，和主流聊天应用侧栏一致。

    返回: [{"thread_id": str, "updated_at": datetime}, ...]
    """
    pool = await _ensure_pool()

    sql = """
        SELECT thread_id,
               MAX((checkpoint->>'ts')::timestamptz) AS updated_at
        FROM checkpoints
        WHERE checkpoint_ns = ''
        GROUP BY thread_id
        ORDER BY updated_at DESC
    """
    async with pool.connection() as conn:
        cur = await conn.execute(sql)  # 池已配置 dict_row，返回的就是 dict 列表
        rows = await cur.fetchall()
    return list(rows)


async def delete_thread(thread_id: str) -> None:
    """删除某个会话在 PostgreSQL 里的全部持久化数据（幂等）。

    复用 checkpointer 自带的 adelete_thread：它会清空
    checkpoints / checkpoint_blobs / checkpoint_writes 三张表里该 thread 的所有行。
    线程不存在时是空操作，调用方无需先判断会话是否存在。
    """
    checkpointer = await get_checkpointer()  # 顺带完成池与建表的初始化
    await checkpointer.adelete_thread(thread_id)


async def close() -> None:
    """释放连接池并重置单例（FastAPI shutdown / 脚本收尾调用），可重复调用。"""
    global _pool, _checkpointer
    if _pool is not None:
        await _pool.close()
    _pool = None
    _checkpointer = None
