import asyncio
import logging

from rag_component.loader import load_txt
from rag_component.splitter import split_txt
from rag_component.embed import embedding_model
from rag_component.milvus import upsertToMilvus, retrieve
from rag_component.rerank import aget_rerank_chunks

logger = logging.getLogger(__name__)


def _print_retrieve_chunks(retrieve_chunks: list[dict]):
    logger.debug("================== 检索结果 ==================")
    for i, chunk in enumerate(retrieve_chunks, start=1):
        id = chunk["entity"]["id"]
        score = chunk["distance"]
        text = chunk["entity"]["text"]
        source = chunk["entity"].get("source", "unknown")

        logger.debug(
            f"Trunk[{i}] | id={id} | score={score:.5f} | source={source} \n{text}\n"
        )

    logger.debug("================== 检索结果 ==================")


def _print_rerank_chunks(rerank_chunks):
    """打印 Rerank 结果（显式接收参数，不再依赖模块级全局变量）"""
    logger.debug("================== Rerank结果 ==================")
    for i, chunk in enumerate(rerank_chunks, start=1):
        relevance_score = chunk.metadata["relevance_score"]
        text = chunk.page_content

        logger.debug(f"Trunk[{i}] | metadata={chunk.metadata} \n{text}\n")

    logger.debug("================== Rerank结果 ==================")


async def upload_new_file(file_path: str):

    # 1) 加载文档：同步调用（保留原有同步实现，未做 to_thread 包装）
    documents = load_txt(file_path)

    # 2) 切分文档：同步调用（纯 CPU 计算）
    chunks = split_txt(documents)
    logger.info(f"{file_path}文档共切分为{len(chunks)}个chunk")

    # 3) 向量化：OpenAIEmbeddings 原生异步接口
    texts = [chunk.page_content for chunk in chunks]
    vectors = await embedding_model.aembed_documents(texts)
    data = [
        {
            "id": i,
            "vector": vectors[i],
            "text": texts[i],
            "source": file_path,
            "metadata": chunks[i].metadata,
        }
        for i in range(len(texts))
    ]

    # 4) 写入 Milvus：AsyncMilvusClient 原生异步
    await upsertToMilvus(data)


async def retrieve_from_vector_db(query: str, limit: int = 10) -> list[dict]:
    # 5) 检索：先把 query 异步向量化，再异步 search
    query_vector = await embedding_model.aembed_query(query)
    retrieve_chunks = await retrieve(query_vector, limit=limit)
    _print_retrieve_chunks(retrieve_chunks)
    return retrieve_chunks


async def compress_trunks(retrieve_chunks: list[dict], query: str) -> list[dict]:
    # 6) Rerank：httpx.AsyncClient 原生异步
    rerank_chunks = await aget_rerank_chunks(retrieve_chunks, query)
    _print_rerank_chunks(rerank_chunks)
    return rerank_chunks


async def main():
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s:%(name)s:%(lineno)d:%(message)s"
    )
    await upload_new_file("assets/demo_txt_1.txt")


if __name__ == "__main__":
    asyncio.run(main())
