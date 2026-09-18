import asyncio
import os
import logging
from typing import Any, Optional, Sequence

import httpx
from dotenv import load_dotenv
from langchain_core.callbacks import Callbacks
from langchain_core.documents import BaseDocumentCompressor, Document
from pydantic import Field

load_dotenv(override=True)
logger = logging.getLogger(__name__)


class SiliconFlowRerank(BaseDocumentCompressor):
    """基于 SiliconFlow 原生 /v1/rerank 接口的重排器

    说明：SiliconFlow 只提供 /v1/rerank（OpenAI/Jina 风格），
    而 langchain_cohere 的 CohereRerank 走的是 Cohere 协议的 /v2/rerank，
    在 SiliconFlow 上必然 404，因此这里自己封装。
    """

    # 以下字段通过 .env / 环境变量读取，也可在构造时显式传入
    base_url: str = Field(default_factory=lambda: os.getenv("SiliconFlow_BASE_URL", ""))
    api_key: Optional[str] = Field(
        default_factory=lambda: os.getenv("SiliconFlow_API_KEY")
    )
    model: Optional[str] = Field(
        default_factory=lambda: os.getenv("SiliconFlow_Reranker_MODEL")
    )
    top_n: int = Field(
        default_factory=lambda: int(os.getenv("TOP_N_RERANK", 3))
    )  # 重排后返回前 top_n 个（0 或负数表示全部返回）
    score_threshold: float = Field(
        default_factory=lambda: float(os.getenv("SCORE_THRESHOLD_RERANK", "0.1"))
    )  # relevance_score 低于该阈值的文档会被过滤（设为 0 或负数即等价于不过滤）
    timeout: float = 60.0  # 单次请求超时（秒）

    def compress_documents(
        self,
        documents: Sequence[Document],
        query: str,
        callbacks: Optional[Callbacks] = None,
    ) -> Sequence[Document]:
        """同步入口占位：本重排器只实现异步版本。

        必须保留此方法——基类 BaseDocumentCompressor 把它声明为抽象方法
        （BaseDocumentCompressor.__abstractmethods__ == {'compress_documents'}），
        删掉该定义会让 SiliconFlowRerank 变成抽象类、无法实例化。

        这里刻意不提供同步实现，让调用立即抛出明确错误，
        避免「以为在用同步版」、实际却悄悄跑线程的隐式行为。
        正确用法：await compressor.acompress_documents(documents=..., query=...)
        """
        raise NotImplementedError(
            "SiliconFlowRerank 只提供异步重排，请改用 "
            "await compressor.acompress_documents(documents=..., query=...)"
        )

    async def acompress_documents(
        self,
        documents: Sequence[Document],
        query: str,
        callbacks: Optional[Callbacks] = None,
    ) -> Sequence[Document]:
        """异步版：对检索到的文档按与 query 的相关性重排。

        这里重写了 LangChain 基类 BaseDocumentCompressor 的同名方法。
        基类的默认实现是 run_in_executor(同步版)——只是换个线程执行；
        本实现改用 httpx.AsyncClient 发真正的异步 HTTP 请求，
        await 等待网络响应期间事件循环可以继续调度其它协程。

        逻辑与最初同步版的 compress_documents 完全一致：返回前 top_n 个中
        relevance_score 不低于 score_threshold 的文档。
        """
        if not documents:  # 空列表直接返回，避免无意义的网络请求
            return []

        # 1) 调用 SiliconFlow 重排接口：POST {base_url}/rerank
        #    用 async with 管理连接生命周期，退出时自动关闭连接池
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            response = await client.post(
                f"{self.base_url.rstrip('/')}/rerank",
                headers={"Authorization": f"Bearer {self.api_key}"},
                json={
                    "model": self.model,
                    "query": query,
                    "documents": [doc.page_content for doc in documents],
                    "top_n": self.top_n,
                },
            )
        response.raise_for_status()  # 非 2xx 直接抛错，便于定位问题
        results: Any = response.json()["results"]  # [{index, relevance_score}, ...]

        # 2) 按返回顺序构造新的 Document，并把打分写进 metadata；
        #    同时过滤掉低于 score_threshold 的低相关文档
        reranked_docs = []
        for item in results:
            score = item["relevance_score"]
            if score < self.score_threshold:
                continue  # 相关度太低，直接丢弃
            origin_doc = documents[item["index"]]
            new_doc = Document(
                page_content=origin_doc.page_content,
                metadata=dict(origin_doc.metadata),  # 复制原 metadata，避免污染原对象
            )
            new_doc.metadata["relevance_score"] = score
            reranked_docs.append(new_doc)
        return reranked_docs


compressor = SiliconFlowRerank()


def _print_rerank_chunks(rerank_chunks):
    """打印 Rerank 结果（显式接收参数，不再依赖模块级全局变量）"""
    logger.debug("================== Rerank结果 ==================")
    for i, chunk in enumerate(rerank_chunks, start=1):
        relevance_score = chunk.metadata["relevance_score"]
        text = chunk.page_content

        logger.debug(f"Chunk[{i}] | metadata={chunk.metadata} \n{text}\n")

    logger.debug("================== Rerank结果 ==================")


async def aget_rerank_chunks(
    retrieve_chunks: list[dict], query: str
) -> Sequence[Document]:
    """把 Milvus 的检索结果转成 Document 后做重排"""
    retrieve_docs = [
        Document(
            page_content=chunk["entity"]["text"], metadata=chunk["entity"]["metadata"]
        )
        for chunk in retrieve_chunks
    ]
    rerank_chunks = await compressor.acompress_documents(
        documents=retrieve_docs, query=query
    )
    _print_rerank_chunks(rerank_chunks)
    return rerank_chunks


async def main():
    """异步冒烟测试：直接验证 acompress_documents"""
    docs = [
        Document(page_content="水果", metadata={"i": 0}),
        Document(page_content="桌子", metadata={"i": 1}),
        Document(page_content="时间", metadata={"i": 2}),
        Document(page_content="动物", metadata={"i": 3}),
        Document(page_content="我们", metadata={"i": 4}),
    ]
    query = "西瓜"
    print(f"Query: {query}")
    for d in await compressor.acompress_documents(documents=docs, query=query):
        print(f"{d.page_content} | relevance_score={d.metadata['relevance_score']:.5f}")


if __name__ == "__main__":
    asyncio.run(main())
