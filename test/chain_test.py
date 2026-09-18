"""
chain_test.py —— RAG 全链路测试脚本（协程/异步版）

流程：加载文档 -> 切分 -> 向量化 -> 写入 Milvus -> 检索 -> Rerank -> 交给 Agent 流式回答

相比同步版：
    1. 全链路由 async/await 驱动，入口是 asyncio.run(main())；
    2. 有原生异步 API 的环节直接使用异步版本：
         - embedding：aembed_documents / aembed_query
         - Milvus   ：AsyncMilvusClient（见 test/milvus.py）
         - Rerank   ：httpx.AsyncClient（见 test/rerank.py）
         - Agent    ：agent.astream 流式输出
    3. 文件加载与文本切分保持同步实现、直接调用——单流程串行脚本下 to_thread
       只有约 0.2 ms 的固定开销、没有并发收益，故不引入包装。
       （注：若将来把该链路接入 FastAPI 等并发场景，见 backend_api/main.py，
       这两步会阻塞事件循环，届时再考虑 to_thread 或原生异步实现。）

注意：原来的 print_retrieve_chunks / print_rerank_chunks 依赖 __main__ 块里的
      模块级全局变量，改成 async def main() 后这些会变成局部变量（触发 NameError），
      因此这里统一改为「显式传参」。
"""

import asyncio
import logging

from test.loader import load_txt
from test.splitter import split_txt
from test.embedding import embedding_model
from test.milvus import upsertToMilvus, retrieve
from test.rerank import aget_rerank_chunks
from test.create_agent import agent

file_path = "assets/demo_txt_1.txt"
query = "当前标准订阅套餐分为哪几档？"


def print_retrieve_chunks(retrieve_chunks: list[dict]):
    """打印 Milvus 检索结果（显式接收参数，不再依赖模块级全局变量）"""
    print("================== 检索结果 ==================")
    for i, chunk in enumerate(retrieve_chunks, start=1):
        id = chunk["entity"]["id"]
        score = chunk["distance"]
        text = chunk["entity"]["text"]
        source = chunk["entity"].get("source", "unknown")

        print(f"Chunk[{i}] | id={id} | score={score:.5f} | source={source} \n{text}\n")

    print("================== 检索结果 ==================")


def print_rerank_chunks(rerank_chunks):
    """打印 Rerank 结果（显式接收参数，不再依赖模块级全局变量）"""
    print("================== Rerank结果 ==================")
    for i, chunk in enumerate(rerank_chunks, start=1):
        relevance_score = chunk.metadata["relevance_score"]
        text = chunk.page_content

        print(f"Chunk[{i}] | metadata={chunk.metadata} \n{text}\n")

    print("================== Rerank结果 ==================")


def assemble_user_prompt(rerank_chunks, query: str) -> str:
    """把 Rerank 后的片段与问题拼成最终提示词（显式传参）"""
    context_blocks = []
    for i, chunk in enumerate(rerank_chunks, start=1):
        metadata = chunk.metadata
        text = chunk.page_content

        context_blocks.append(f"[片段{i} | metadata={metadata}]\n{text}")

    context = "\n\n".join(context_blocks)
    return f"""上下文：
    {context}

    问题：
    {query}
    """


async def stream_answer(user_prompt: str):
    """把拼好的提示词交给 Agent，用 astream 流式逐段打印回答。

    参考 agent_core/llm_client.py 的 ask_stream：
    stream_mode="messages" + version="v1" 时，每个 chunk 形如 (消息片段, 元数据)，
    取 chunk[0].content 即为本次新增的文本。
    """
    print("====================最终回答====================")
    async for chunk in agent.astream(
        {"messages": [{"role": "user", "content": user_prompt}]},
        stream_mode="messages",
        version="v1",
    ):
        content = chunk[0].content
        if content:  # 跳过空片段
            print(content, end="", flush=True)
    print()  # 结尾补一个换行，避免提示符与回答粘在一起
    print("====================回答结束====================")


async def main():
    """RAG 全链路：网络环节（embedding / Milvus / Rerank / Agent）全部 await 异步执行；
    文件加载与文本切分沿用同步实现直接调用。
    """
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s:%(name)s:%(lineno)d:%(message)s"
    )
    logger = logging.getLogger(__name__)

    # —— 可选：验证事件循环没有被阻塞 ——
    # 取消下面注释后，若 embedding / 检索 / 重排期间心跳仍在持续打印，
    # 就说明耗时的阻塞调用确实被移出了事件循环（默认注释以免干扰正常输出）。

    async def heartbeat():
        while True:
            print("[heartbeat] 事件循环仍在运行")
            await asyncio.sleep(5)

    hb_task = asyncio.create_task(heartbeat())

    # 1) 加载文档：同步调用（保留原有同步实现，未做 to_thread 包装）
    documents = load_txt(file_path)

    # 2) 切分文档：同步调用（纯 CPU 计算）
    chunks = split_txt(documents)
    logger.info(f"文档共切分为{len(chunks)}个chunk")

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

    # 5) 检索：先把 query 异步向量化，再异步 search
    query_vector = await embedding_model.aembed_query(query)
    retrieve_chunks = await retrieve(query_vector, limit=10)
    print_retrieve_chunks(retrieve_chunks)

    # 6) Rerank：httpx.AsyncClient 原生异步
    rerank_chunks = await aget_rerank_chunks(retrieve_chunks, query)
    print_rerank_chunks(rerank_chunks)

    # 7) 拼提示词，交给 Agent 流式回答
    user_prompt = assemble_user_prompt(rerank_chunks, query)
    await stream_answer(user_prompt)

    # 若启用了上面的心跳协程，这里记得取消
    hb_task.cancel()


if __name__ == "__main__":
    asyncio.run(main())
