import os
from typing import Any, Optional, Sequence

import httpx
from dotenv import load_dotenv
from langchain_core.callbacks import Callbacks
from langchain_core.documents import BaseDocumentCompressor, Document
from pydantic import Field

load_dotenv(override=True)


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
    top_n: int = 3  # 重排后返回前 top_n 个（0 或负数表示全部返回）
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
        """对检索到的文档按与 query 的相关性重排，返回前 top_n 个中
        relevance_score 不低于 score_threshold 的文档"""
        if not documents:  # 空列表直接返回，避免无意义的网络请求
            return []

        # 1) 调用 SiliconFlow 重排接口：POST {base_url}/rerank
        response = httpx.post(
            f"{self.base_url.rstrip('/')}/rerank",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={
                "model": self.model,
                "query": query,
                "documents": [doc.page_content for doc in documents],
                "top_n": self.top_n,
            },
            timeout=self.timeout,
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


compressor = SiliconFlowRerank(top_n=os.getenv("TOP_N_Reranker", 3))


def get_rerank_chunks(retrieve_chunks, query: str) -> Sequence[Document]:
    """把 Milvus 的检索结果转成 Document 后做重排"""
    retrieve_docs = [
        Document(
            page_content=chunk["entity"]["text"], metadata=chunk["entity"]["metadata"]
        )
        for chunk in retrieve_chunks
    ]
    return compressor.compress_documents(documents=retrieve_docs, query=query)


if __name__ == "__main__":
    docs = [
        Document(page_content="水果", metadata={"i": 0}),
        Document(page_content="桌子", metadata={"i": 1}),
        Document(page_content="时间", metadata={"i": 2}),
        Document(page_content="动物", metadata={"i": 3}),
        Document(page_content="我们", metadata={"i": 4}),
    ]
    query = "西瓜"
    print(f"Query: {query}")
    for d in compressor.compress_documents(documents=docs, query=query):
        print(f"{d.page_content} | relevance_score={d.metadata['relevance_score']:.5f}")
