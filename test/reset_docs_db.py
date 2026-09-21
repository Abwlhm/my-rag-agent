r"""reset_docs_db.py —— 重建"知识库文档"这套存储（谨慎使用：会清空已入库的内容）

做两件事：
    1. 删除并重建 Milvus 的 docs 集合（db.milvus.client.recreate_docs_collec）；
    2. 清空 PostgreSQL 的 documents 台账表。

适用场景：集合结构发生变化、无法再增量使用时（例如主键从 int 改成 string 的那次改动）。
注意：assets 下已上传的原始文件**不会**被删除；确实想清空就手动删目录。

运行（cwd 必须是工作区根目录）：
    & "D:\Python\Python314\python.exe" -m test.reset_docs_db
"""

import asyncio
import logging

from db.milvus import client as milvus
from db.postgres import connection
from db.postgres import documents as doc_table


async def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s:%(name)s:%(lineno)d:%(message)s"
    )

    # 建库 + 切库（不存在时创建）
    await milvus.create_rag_db()

    # 打印一下重建前的集合结构，便于对比（也是校验 schema 改动是否生效的最直接方式）
    if await milvus.get_client().has_collection(collection_name=milvus.collection_name):
        print("重建前的集合结构：")
        print(await milvus.get_client().describe_collection(collection_name=milvus.collection_name))

    # 1) 重建集合（内部会把就绪标记置位）
    await milvus.recreate_docs_collec()
    print("重建后的集合结构：")
    print(await milvus.get_client().describe_collection(collection_name=milvus.collection_name))

    # 2) 清空台账表（与向量库保持同一状态：两边都空）
    cleared = await doc_table.clear_documents()
    print(f"已清空 documents 台账表：{cleared} 行")

    print(f"docs 集合当前 chunk 数：{await milvus.count_chunks()}")

    # 3) 收尾：Milvus 客户端与 Postgres 连接池都要显式关闭。
    # 不关池子的话，进程退出时池的后台补连任务会报 "error connecting in 'pool-1'"
    # 并拖住进程不退出（实测：脚本打完 DONE! 后 shell 迟迟不返回）。
    await milvus.aclose()
    await connection.close()
    print("\nDONE!")


if __name__ == "__main__":
    # Windows 上 psycopg 异步需要 SelectorEventLoop（同 test/persistence_check.py）
    asyncio.run(main(), loop_factory=asyncio.SelectorEventLoop)
