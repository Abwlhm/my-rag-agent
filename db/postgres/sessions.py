"""sessions.py —— 会话（thread）维度的查询与删除

数据来源不是自建表，而是 LangGraph checkpointer 写下的 checkpoints 表：
一个会话每轮问答都会写入多条 checkpoint，所以这里按 thread_id 聚合，
取最新一条的时间作为该会话的"最近活跃时间"。

职责边界：
    - 只做"会话相关的读取与删除"，不负责连接池的创建（那是 connection.py 的事）；
    - 不碰 Milvus、不碰业务（"对话历史转前端格式"等属于 agent_core）。
依赖方向：db 层内部可以相互依赖（sessions → connection），但绝不反向 import 上层。

对外接口（全部 async）：
    list_threads()      列出现有会话（原生 SQL 读 checkpoints 表）
    delete_thread()     删除某个会话的全部持久化数据（幂等）
"""

from db.postgres.connection import ensure_pool, get_checkpointer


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
    pool = await ensure_pool()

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
