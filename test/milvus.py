import asyncio
import logging

from pymilvus import AsyncMilvusClient
from rich import print as rprint
from test.embedding import embedding_model

# ---- 异步 Milvus 客户端 ----
# 说明：AsyncMilvusClient 构造时不会真正建立连接（已确认 __init__ 不触碰事件循环），
#       首次发起请求时由内部 _get_connection() 自动建连（懒加载），
#       所以可以在模块级安全地创建它。
client = AsyncMilvusClient("http://127.0.0.1:19530")
db_name = "rag_demo"
collection_name = "docs"
Embedding_DIM = 4096

logging.basicConfig(
        level=logging.INFO, format="%(levelname)s:%(name)s:%(lineno)d:%(message)s"
    )
logger = logging.getLogger(__name__)

async def create_rag_db():

    existed_databases = await client.list_databases()

    logger.info("Existed_databases:")
    for db in existed_databases:
        logger.info(db)
    logger.info("-" * 50)

    if db_name not in existed_databases:
        await client.create_database(db_name=db_name)

    logger.info("Existed_databases:")
    for db in await client.list_databases():
        logger.info(db)
    logger.info("-" * 50)


async def create_docs_collec():
    """（重建）创建 docs 集合并打印集合列表：异步版。

    与同步版逻辑完全一致，只是每个网络调用都加了 await。
    """
    # 列出已有数据库（异步 RPC）
    existed_databases = await client.list_databases()

    logger.info("Existed_databases:")
    for db in existed_databases:
        logger.info(db)
    logger.info("-" * 50)

    # 目标数据库不存在则先创建
    if db_name not in existed_databases:
        await client.create_database(db_name=db_name)

    # 切换当前 database，后续操作都在这个库内进行
    await client.use_database(db_name=db_name)

    # 集合已存在则先删除，保证每次都是全新数据
    if await client.has_collection(collection_name=collection_name):
        await client.drop_collection(collection_name=collection_name)

    # 快速建集合：pymilvus 内部会自动创建 AUTOINDEX 索引并 load，
    # 因此建完后可以直接 upsert / search
    await client.create_collection(
        collection_name=collection_name,
        dimension=Embedding_DIM,
        metric_type="COSINE",
        auto_id=False,
    )
    await list_collections()


async def list_collections():
    """打印当前库中所有集合名：异步版"""
    existed_collections = await client.list_collections()
    logger.info("Existed collections:")
    for collec in existed_collections:
        logger.info(collec)
    logger.info("-" * 50)


async def upsertToMilvus(data: list[dict]):
    """重建集合并写入数据，最后 flush 保证数据可检索：异步版"""
    await create_docs_collec()
    upsert_res = await client.upsert(
        collection_name=collection_name,
        data=data,
    )
    logger.info(f"Upsert result : {upsert_res}")
    logger.info("-" * 50)
    # flush 让刚写入的数据落盘，否则紧接着检索可能查不到
    await client.flush(collection_name=collection_name)

    stats = await client.get_collection_stats(collection_name=collection_name)
    logger.info(f"{collection_name} stats: {stats}")
    logger.info("-" * 50)


async def retrieve(query_vector: list[float], limit: int = 10) -> list[dict]:
    """向量检索，返回第一条 query 的命中列表：异步版。

    返回结构与同步版完全一致（每项形如
    {"id": ..., "distance": ..., "entity": {...}}），因此上层代码无需改动。
    """
    results = await client.search(
        collection_name=collection_name,
        data=[query_vector],
        limit=limit,
        output_fields=["id", "text", "source", "metadata"],
    )
    return results[0]


async def main():
    """独立冒烟测试：不依赖 chain_test.py 也能验证异步 Milvus 全链路"""
    # 确保数据库存在（不存在则创建），否则 use_database 会抛错
    if db_name not in await client.list_databases():
        await client.create_database(db_name=db_name)
    await client.use_database(db_name=db_name)

    await list_collections()
    # 注意：原同步版这里写成 has_collections（多了个 s）会抛 AttributeError，
    #       改为异步版时一并修正为 has_collection
    if await client.has_collection(collection_name=collection_name):
        await client.drop_collection(collection_name=collection_name)
    await client.create_collection(
        collection_name=collection_name,
        dimension=Embedding_DIM,
        metric_type="COSINE",
        auto_id=False,
    )

    await list_collections()
    metadata = await client.describe_collection(collection_name=collection_name)
    rprint(metadata)

    texts = ["水果", "家具", "宇宙", "漂亮"]
    # 这里改用异步 embedding，顺手验证 aembed_documents 可用
    vectors = await embedding_model.aembed_documents(texts)

    data = [
        {"id": i, "vector": vectors[i], "text": texts[i]} for i in range(len(texts))
    ]
    insert_res = await client.upsert(
        collection_name=collection_name,
        data=data,
    )
    print("insert result : ", insert_res)
    print("-" * 50)
    await client.flush(collection_name=collection_name)

    stats = await client.get_collection_stats(collection_name=collection_name)
    print("stats : ", stats)
    print("-" * 50)

    results = await client.query(
        collection_name=collection_name,
        filter="",
        output_fields=["id", "text"],
        limit=100,
    )

    for res in results:
        print(res)
    print("-" * 50)

    query = "好看"
    query_vector = await embedding_model.aembed_query(query)
    results = await client.search(
        collection_name=collection_name,
        data=[query_vector],
        limit=10,
        output_fields=["id", "text"],
    )

    print("query:", query)
    for res in results[0]:
        print(res)
    print("-" * 50)

    # 关闭客户端，释放连接
    await client.close()

    print("\n\nDONE!")


if __name__ == "__main__":
    asyncio.run(create_rag_db())
