"""documents.py —— 文档台账（PostgreSQL）：记录"哪些文档入了库、分了多少块、状态如何"

为什么需要这张表（而不是只靠 Milvus）：
    Milvus 里只有 chunk 级数据，虽然每个 chunk 都带 source 字段，但向量库里没有
    "文档"这个概念——想列出文档要么扫全表去重（chunk 多时很慢、还受 query 的
    16384 行上限约束），要么拿不到"上传中 / 上传失败"这类状态。
    所以另立一张台账表，作为 Web 端"文档列表"的唯一数据来源：

        documents 表  ←— source（相对路径，posix 风格）—→  Milvus 集合里的 chunk

职责边界（与 connection.py 保持一致）：
    - 只做"文档元数据的增删改查"，不碰 Milvus、不碰 LLM、不碰文件系统；
    - 只依赖 psycopg 与 connection.py，**绝不 import 上层的
      services / agent_core / rag_component**，
      保证依赖方向单向：backend_api → {agent_core, services} → db → PostgreSQL。

对外接口（全部 async）：
    ensure_table()      幂等建表（首次调用时执行，Web 端与测试脚本都会调用）
    register_upload()   登记一次上传（同 source 则复用原行，状态重置为 parsing）
    mark_ready()        标记入库成功并写入 chunk 数
    mark_failed()       标记入库失败并记录原因
    list_documents()    列出全部文档（按最近更新倒序）
    get_document()      按 id 取单条（不存在返回 None）
    find_by_source()    按 source 取单条（不存在返回 None）
    delete_document()   按 id 删除台账行（幂等）
    list_categories()   已有分类去重列表（给前端 datalist 当候选）
"""

import asyncio

from db.postgres.connection import ensure_pool

# 入库状态：解析中 / 已入库 / 失败
# 说明：这里只是用来避免拼错字符串的常量，表里存的就是这几段文本
STATUS_PARSING = "parsing"
STATUS_READY = "ready"
STATUS_FAILED = "failed"

# 建表语句：字段含义逐条写清楚，方便后续排错
#   id          文档编号（uuid4 hex）。同时是 Milvus 里 chunk 主键的前缀（f"{id}_{序号}"）
#   file_name   用户看到的文件名（可被前端改名，与磁盘上的文件名不一定相同）
#   category    分类（允许空串，表示未分类）
#   source      Milvus chunk 里的 source 字段值 = 磁盘相对路径，posix 风格，如 assets/math/a.pdf
#   唯一约束放在 source 上：一次上传的"覆盖判定"就是"同分类 + 同名 = 同一个 source"
#   stored_path 磁盘上的实际路径（与 source 相同或为其绝对形式；保留是为了以后能重建索引）
#   file_size   原始文件字节数
#   chunk_count 切分出的 chunk 数（失败时为 0）
#   status      parsing / ready / failed
#   error       失败原因（status=failed 时有意义，其它情况为 NULL）
CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS documents (
    id           TEXT PRIMARY KEY,
    file_name    TEXT        NOT NULL,
    category     TEXT        NOT NULL DEFAULT '',
    source       TEXT        NOT NULL UNIQUE,
    stored_path  TEXT        NOT NULL,
    file_size    BIGINT      NOT NULL DEFAULT 0,
    chunk_count  INTEGER     NOT NULL DEFAULT 0,
    status       TEXT        NOT NULL,
    error        TEXT,
    created_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at   TIMESTAMPTZ NOT NULL DEFAULT now()
)
"""

# 列表默认按 updated_at 倒序，给它建个索引（数据量小其实用不上，属于习惯性防御）
CREATE_INDEX_SQL = """
CREATE INDEX IF NOT EXISTS documents_updated_at_idx ON documents (updated_at DESC)
"""

# 懒加载标记：建表是幂等 DDL，但没必要每次请求都发一次
_table_ready = False
# Python 3.10+ 的 Lock 不再绑定创建时的事件循环，模块级安全（与 postgres.py 同理）
_table_lock = asyncio.Lock()


async def ensure_table() -> None:
    """幂等建表：首次调用真正执行 DDL，之后直接返回。"""
    global _table_ready
    if _table_ready:
        return

    async with _table_lock:
        if _table_ready:
            return
        pool = await ensure_pool()  # 顺带完成连接池初始化
        async with pool.connection() as conn:
            await conn.execute(CREATE_TABLE_SQL)
            await conn.execute(CREATE_INDEX_SQL)
        _table_ready = True


async def register_upload(
    *,
    doc_id: str,
    file_name: str,
    category: str,
    source: str,
    stored_path: str,
    file_size: int,
) -> str:
    """登记一次上传，并把该文档的状态重置为"解析中"。

    "覆盖"语义就在这里落地：source 有唯一约束，冲突时走 UPDATE 而不是插新行——
    - 复用原来的 id（Milvus 里旧 chunk 已由调用方按 source 删除，不影响）；
    - chunk_count 归零、error 清空、状态回到 parsing。

    返回：实际生效的文档编号（新上传是传入的 doc_id，覆盖场景是库里原有的 id）。
    """
    await ensure_table()

    sql = """
        INSERT INTO documents
            (id, file_name, category, source, stored_path, file_size,
             chunk_count, status, error)
        VALUES (%s, %s, %s, %s, %s, %s, 0, %s, NULL)
        ON CONFLICT (source) DO UPDATE SET
            file_name   = EXCLUDED.file_name,
            category    = EXCLUDED.category,
            stored_path = EXCLUDED.stored_path,
            file_size   = EXCLUDED.file_size,
            chunk_count = 0,
            status      = EXCLUDED.status,
            error       = NULL,
            updated_at  = now()
        RETURNING id
    """
    params = (
        doc_id,
        file_name,
        category,
        source,
        stored_path,
        file_size,
        STATUS_PARSING,
    )

    pool = await ensure_pool()
    async with pool.connection() as conn:
        cur = await conn.execute(sql, params)
        row = await cur.fetchone()

    # 池配置了 row_factory=dict_row，因此这里拿到的是 dict
    return str(row["id"]) if row else doc_id


async def mark_ready(doc_id: str, chunk_count: int) -> None:
    """标记入库成功：写入 chunk 数、清空错误信息。"""
    await ensure_table()
    sql = """
        UPDATE documents
        SET status = %s, chunk_count = %s, error = NULL, updated_at = now()
        WHERE id = %s
    """
    pool = await ensure_pool()
    async with pool.connection() as conn:
        await conn.execute(sql, (STATUS_READY, chunk_count, doc_id))


async def mark_failed(doc_id: str, error: str) -> None:
    """标记入库失败：记录原因，chunk 数归零（旧 chunk 已在覆盖流程里删掉）。"""
    await ensure_table()
    sql = """
        UPDATE documents
        SET status = %s, chunk_count = 0, error = %s, updated_at = now()
        WHERE id = %s
    """
    pool = await ensure_pool()
    async with pool.connection() as conn:
        await conn.execute(sql, (STATUS_FAILED, error[:2000], doc_id))


async def list_documents() -> list[dict]:
    """列出全部文档，最近更新的排前面（Web 端"文档列表"直接用它）。"""
    await ensure_table()
    sql = """
        SELECT id, file_name, category, source, stored_path, file_size,
               chunk_count, status, error, created_at, updated_at
        FROM documents
        ORDER BY updated_at DESC
    """
    pool = await ensure_pool()
    async with pool.connection() as conn:
        cur = await conn.execute(sql)
        rows = await cur.fetchall()
    return list(rows)


async def get_document(doc_id: str) -> dict | None:
    """按文档编号取一条，不存在时返回 None。"""
    await ensure_table()
    sql = """
        SELECT id, file_name, category, source, stored_path, file_size,
               chunk_count, status, error, created_at, updated_at
        FROM documents
        WHERE id = %s
    """
    pool = await ensure_pool()
    async with pool.connection() as conn:
        cur = await conn.execute(sql, (doc_id,))
        row = await cur.fetchone()
    return dict(row) if row else None


async def find_by_source(source: str) -> dict | None:
    """按 source（相对路径）取一条，不存在时返回 None。"""
    await ensure_table()
    sql = "SELECT id, source, status FROM documents WHERE source = %s"
    pool = await ensure_pool()
    async with pool.connection() as conn:
        cur = await conn.execute(sql, (source,))
        row = await cur.fetchone()
    return dict(row) if row else None


async def delete_document(doc_id: str) -> bool:
    """按文档编号删除台账行：删掉了返回 True，本来就不存在返回 False（幂等）。"""
    await ensure_table()
    sql = "DELETE FROM documents WHERE id = %s RETURNING id"
    pool = await ensure_pool()
    async with pool.connection() as conn:
        cur = await conn.execute(sql, (doc_id,))
        row = await cur.fetchone()
    return row is not None


async def list_categories() -> list[str]:
    """已有分类（去重、升序），前端用它渲染 datalist 候选。"""
    await ensure_table()
    sql = """
        SELECT DISTINCT category
        FROM documents
        WHERE category <> ''
        ORDER BY category
    """
    pool = await ensure_pool()
    async with pool.connection() as conn:
        cur = await conn.execute(sql)
        rows = await cur.fetchall()
    return [str(row["category"]) for row in rows]


async def clear_documents() -> int:
    """清空整张台账表，返回删除的行数（配合重建 Milvus 集合时使用）。

    只给重置脚本 / 测试用；日常删除请走 delete_document（要同步清 Milvus chunk）。
    """
    await ensure_table()
    sql = "DELETE FROM documents"
    pool = await ensure_pool()
    async with pool.connection() as conn:
        cur = await conn.execute(sql)
    return cur.rowcount or 0
