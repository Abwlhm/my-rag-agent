"""client.py —— Milvus 向量库客户端：库/集合准备 + chunk 级增删查与向量检索

职责边界（db 层只管"数据放哪、怎么存取"，不含业务逻辑）：
    - 本模块只依赖 pymilvus 与 python-dotenv，**绝不 import 上层的
      services / agent_core / rag_component**（依赖方向：上层 → db，单向）；
    - "解析文档、切分、向量化"属于 rag_component，本模块只接收现成的向量与文本。

配置全部来自 .env（与 db/postgres/connection.py 读 POSTGRESQL_DB_URL 的风格一致）：
    MILVUS_URI               Milvus 服务地址
    MILVUS_DB_NAME           库名（不存在时自动创建）
    MILVUS_COLLECTION_NAME   集合名（存放文档 chunk）
    MILVUS_EMBEDDING_DIM     向量维度，必须与 SiliconFlow_Embedding_MODEL 的真实维度一致

对外接口（除 get_client 外全部 async）：
    get_client()              取当前客户端（同步函数）
    create_rag_db()           建库（不存在时）+ 切库
    ensure_docs_collection()  幂等保证库与集合存在（上传链路入口）
    recreate_docs_collec()    删除并重建集合（仅供手动重置数据）
    upsertToMilvus()          按主键 upsert chunk 并 flush
    delete_chunks_by_source() 按 source 删除某文档的全部 chunk（幂等）
    count_chunks()            统计 chunk 数（整个集合或单个 source）
    retrieve()                向量检索
    aclose()                  关闭客户端（shutdown / 脚本收尾）
"""

import asyncio
import logging
import os

from dotenv import load_dotenv
from pymilvus import AsyncMilvusClient

# 与项目其它模块保持一致：加载 .env，且后加载的覆盖进程里已有的同名变量
load_dotenv(override=True)

# ---- Milvus 连接与集合配置（默认值与从前的硬编码完全一致）----
MILVUS_URI = os.getenv("MILVUS_URI", "http://127.0.0.1:19530")
db_name = os.getenv("MILVUS_DB_NAME", "rag_demo")
collection_name = os.getenv("MILVUS_COLLECTION_NAME", "docs")
# 维度必须转成 int：建集合时 pymilvus 会用它校验向量维度
Embedding_DIM = int(os.getenv("MILVUS_EMBEDDING_DIM", "4096"))

logger = logging.getLogger(__name__)

# ---- 异步 Milvus 客户端（模块级单例，统一通过 get_client() 访问）----
# 说明：AsyncMilvusClient 构造时不会真正建立连接（已确认 __init__ 不触碰事件循环），
#       首次发起请求时由内部 _get_connection() 自动建连（懒加载），
#       所以可以在模块级安全地创建它。
# 注意：create_rag_db() 会**替换**这个实例，所以不要在别处
#       `from db.milvus.client import client` 按值导入，一律用 get_client() 现取。
_client = AsyncMilvusClient(uri=MILVUS_URI, db_name=db_name)


def get_client() -> AsyncMilvusClient:
    """取当前生效的 Milvus 客户端。

    同步函数（构造客户端不涉及事件循环，无需 await）。
    用访问器而不是直接暴露模块变量，是为了避免"按值导入拿到旧实例"：
    create_rag_db() 建库时会换掉 _client。
    """
    return _client


# ---- 集合是否已就绪的懒加载标记 ----
# ensure_docs_collection() 每次上传都会被调用，成功一次后就发 RPC 了；失败时保持 False，
# 下次调用还能重试（比如 Milvus 当时没启动）。
_ready = False
_ready_lock = asyncio.Lock()


async def create_rag_db():
    """建库（不存在时）+ 切换客户端到 rag_demo 库。

    注意：它会**换掉模块级单例 _client**（用不带 db_name 的客户端来建库，
    因为带 db_name 的客户端在库不存在时无法创建库），所以调用后要把 _ready 复位，
    让下一次 ensure_docs_collection() 重新检查集合。
    """
    global _client, _ready
    _client = AsyncMilvusClient(uri=MILVUS_URI)
    milvus_client = get_client()  # 刚换上的那个实例

    existed_databases = await milvus_client.list_databases()

    logger.info("================== Existed_databases ==================")
    for db in existed_databases:
        logger.info(db)
    logger.info("================== Existed_databases ==================")

    if db_name not in existed_databases:
        await milvus_client.create_database(db_name=db_name)

    logger.info("================== Existed_databases ==================")
    for db in await milvus_client.list_databases():
        logger.info(db)
    logger.info("================== Existed_databases ==================")

    await milvus_client.use_database(db_name=db_name)

    # 客户端换了：集合就绪标记失效，下次 ensure 会重新查一次
    _ready = False


async def ensure_docs_collection():
    """幂等：保证数据库与 docs 集合都存在，并让客户端切到该库。

    与 recreate_docs_collec() 的关键区别是**不会删掉已有集合**，
    因此它是"追加写入"链路（上传文档）的入口；想推倒重来请用 recreate_docs_collec()。

    集合结构（快速建集合，pymilvus 自动建 AUTOINDEX 索引并 load）：
        id        VARCHAR 主键，值形如 "<doc_id>_<chunk序号>"
        vector    FLOAT_VECTOR(4096)，COSINE
        text/source/metadata  放在动态字段 $meta 里（快速建集合默认开启）
        —— 已验证：普通标识符可以直接写进 filter 表达式（source == "assets/a.pdf"），
           不需要写成 $meta["source"] 这种形式。
    """
    global _ready
    if _ready:
        return

    async with _ready_lock:
        if _ready:
            return

        milvus_client = get_client()

        # 1) 库不存在就先建（用临时客户端，见 create_rag_db 的说明）
        existed_databases = await milvus_client.list_databases()
        if db_name not in existed_databases:
            temp_client = AsyncMilvusClient(uri=MILVUS_URI)
            try:
                await temp_client.create_database(db_name=db_name)
            finally:
                await temp_client.close()

        # 2) 切库（每个客户端都要切一次）
        await milvus_client.use_database(db_name=db_name)

        # 3) 集合不存在才建
        if not await milvus_client.has_collection(collection_name=collection_name):
            await milvus_client.create_collection(
                collection_name=collection_name,
                dimension=Embedding_DIM,
                metric_type="COSINE",
                auto_id=False,
                # 主键用字符串：id = f"{doc_id}_{序号}"，跨文档天然不冲突；
                # 用原来的 id=i（int）时，第二次上传会覆盖掉第一次的数据。
                id_type="string",
                max_length=512,  # VARCHAR 主键必须给最大长度
            )

        _ready = True


async def recreate_docs_collec():
    """（重建）删掉 docs 集合再新建：仅供手动重置数据使用。

    **上传链路不要调用它**——那会把库里已有的文档全部清空。
    当前唯一调用方是 test/reset_docs_db.py（数据重置脚本）。
    """
    global _ready
    milvus_client = get_client()
    if await milvus_client.has_collection(collection_name=collection_name):
        await milvus_client.drop_collection(collection_name=collection_name)

    await milvus_client.create_collection(
        collection_name=collection_name,
        dimension=Embedding_DIM,
        metric_type="COSINE",
        auto_id=False,
        id_type="string",
        max_length=512,
    )
    # 刚建好的空集合：就绪标记置位（下次 ensure 不必再发 RPC 查询）
    _ready = True
    await _list_collections()


async def _list_collections():
    """打印当前库中所有集合名：异步版"""
    milvus_client = get_client()
    existed_collections = await milvus_client.list_collections()
    logger.info("Existed collections:")
    for collec in existed_collections:
        logger.info(collec)
    logger.info("-" * 50)


def _filter_string_literal(value: str) -> str:
    """把 Python 字符串转成 Milvus filter 表达式里的字符串字面量。

    只需转义反斜杠与双引号；项目里 source 统一用 posix 相对路径，
    正常不会有这两种字符，这里属于兜底。
    """
    escaped = value.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


async def upsertToMilvus(data: list[dict]):
    """把 chunk 数据写入 docs 集合，最后 flush 保证立即可检索：异步版。

    与旧版的关键区别：**不再重建集合**。旧版每次上传都会 drop 掉整个集合，
    结果是"上传第二个文件时第一个文件的数据全没了"；现在只保证集合存在，
    然后按主键 upsert（追加 / 覆盖）。
    """
    await ensure_docs_collection()
    milvus_client = get_client()
    upsert_res = await milvus_client.upsert(
        collection_name=collection_name,
        data=data,
    )
    logger.info(f"Upsert result : {upsert_res}")
    logger.info("-" * 50)
    # flush 让刚写入的数据落盘，否则紧接着检索可能查不到
    await milvus_client.flush(collection_name=collection_name)

    stats = await milvus_client.get_collection_stats(collection_name=collection_name)
    logger.info(f"{collection_name} stats: {stats}")
    logger.info("-" * 50)


async def delete_chunks_by_source(source: str) -> int:
    """按 source 删除某个文档的全部 chunk（覆盖上传 / 删除文档时调用）。

    返回实际删除的条数；该 source 不存在时返回 0（幂等）。
    """
    await ensure_docs_collection()
    milvus_client = get_client()
    res = await milvus_client.delete(
        collection_name=collection_name,
        filter=f"source == {_filter_string_literal(source)}",
    )
    # 删除也要 flush：否则紧接着的 count/query 可能仍看到快照里的旧数据
    await milvus_client.flush(collection_name=collection_name)
    return int(res.get("delete_count", 0)) if isinstance(res, dict) else 0


async def count_chunks(source: str | None = None) -> int:
    """统计 chunk 数：source=None 时统计整个集合，否则只统计某个文档。

    当前调用方：test/docs_check.py 与 test/reset_docs_db.py（测试 / 重置场景）。
    """
    await ensure_docs_collection()
    milvus_client = get_client()
    expr = "" if source is None else f"source == {_filter_string_literal(source)}"
    result = await milvus_client.query(
        collection_name=collection_name,
        filter=expr,
        output_fields=["count(*)"],
    )
    if not result:
        return 0
    return int(result[0].get("count(*)", 0))


async def aclose():
    """关闭 Milvus 客户端（FastAPI shutdown / 脚本收尾时调用）。

    Web 端不直接调用本函数：由 services.document_service.aclose() 转发，
    这样 backend_api 不必认识 Milvus。
    """
    await get_client().close()


async def retrieve(query_vector: list[float], limit: int = 10) -> list[dict]:
    """向量检索，返回第一条 query 的命中列表：异步版。

    返回结构：每项形如 {"id": ..., "distance": ..., "entity": {...}}，
    供 rag_component.pipeline / rerank 直接消费。
    """
    milvus_client = get_client()
    results = await milvus_client.search(
        collection_name=collection_name,
        data=[query_vector],
        limit=limit,
        output_fields=["id", "text", "source", "metadata"],
    )
    return results[0]
