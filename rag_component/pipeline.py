"""pipeline.py —— RAG 入库流水线与检索入口（原 vector_db.py）

职责：把"已经落盘的文档"变成"可检索的向量"：
    解析（loader）→ 切分（splitter）→ 向量化（embedding）→ 写入向量库（db.milvus.client）

改名原因：真正碰数据库的只有最后一步（调用 db.milvus.client），本模块本身是流水线
    编排，名字里再带 db 会让人误以为它属于存储层。

依赖方向：本模块依赖 db（存储）与 rag_component 内部组件，**不被 db 反向依赖**。

对外接口：
    ingest_file()              文档入库全流程（带进度回调），返回 chunk 数
    upload_new_file()          最简用法（脚本 / 冒烟测试）
    retrieve_from_vector_db()  检索入口（向量化 + Milvus 检索）
"""

import asyncio
import inspect
import logging
import uuid
from collections.abc import Awaitable, Callable
from pathlib import Path

from constants import STEP_PERCENT  # 跨层共享的进度常量（定义见 constants.py）
from db.milvus.client import create_rag_db, upsertToMilvus, retrieve
from rag_component.embedding import embedding_model
from rag_component.loader import aload_document
from rag_component.splitter import split_docs

logger = logging.getLogger(__name__)

# 各阶段完成时的总进度百分比（前端进度条用）。
# "保存文件"那一步在 API 层（要边收字节边限流），所以这里也把它列上，方便统一维护。
# 说明：常量的定义已抽到顶层 constants.py（见本文件顶部 import）——
# 它同时被本模块与 services/document_service.py 使用，
# 定义在任何一层都会让另一层产生反向依赖。

# 进度回调：同步、异步都支持，收到的事件形如
# {"step": "parse", "status": "running", "message": "...", "percent": 30}
ProgressCallback = Callable[[dict], Awaitable[None] | None]

# 向量化的分批大小：一次塞太多文本容易被嵌入服务按条数/长度拒掉；
# 分批还能让日志与进度里看到"已向量化 n/N 个 chunk"的推进情况
EMBED_BATCH_SIZE = 32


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


async def _emit(
    on_progress: ProgressCallback | None,
    step: str,
    status: str,
    message: str,
    *,
    percent: int | None = None,
) -> None:
    """把一条进度事件交给回调。

    没有回调就直接返回（脚本调用不需要关心进度）；
    回调是同步函数还是协程函数都能用——协程会在这里被 await。
    """
    if on_progress is None:
        return
    event: dict = {"step": step, "status": status, "message": message}
    if percent is not None:
        event["percent"] = percent
    result = on_progress(event)
    if inspect.isawaitable(result):
        await result


async def ingest_file(
    file_path: str,
    *,
    doc_id: str,
    source: str | None = None,
    file_name: str | None = None,
    category: str = "",
    on_progress: ProgressCallback | None = None,
    embed_batch_size: int = EMBED_BATCH_SIZE,
) -> int:
    """把一个已经落盘的文档：解析 → 切分 → 向量化 → 写入 Milvus，返回 chunk 数。

    参数：
        file_path        磁盘上的文件路径（上传链路里指向 .part 临时文件）
        doc_id           文档编号（uuid4 hex）。写进 chunk 主键：f"{doc_id}_{序号}"，
                         保证"不同文档之间""同一文档多次上传"都不会撞主键
                         （老版本用 id=i 这种全局序号，第二次上传必然覆盖第一次）
        source           写进 Milvus 的 source 字段（相对路径，posix 风格）；
                         缺省用 file_path 本身
        file_name        展示用文件名，写进 chunk metadata；缺省取路径的 basename
        category         分类，写进 chunk metadata；可为空串
        on_progress      进度回调（可同步可异步），事件结构见 _emit
        embed_batch_size 向量化分批大小

    调用方职责（本函数只管"内容入库"，不碰文件移动/台账）：
        - 覆盖上传时先按 source 删掉旧 chunk（见 services/document_service.py）；
        - 本函数成功返回后，再把临时文件改名成正式文件。
    失败时直接抛异常，由调用方决定怎么收尾（标记失败、清理临时文件等）。
    """
    source = source or Path(file_path).as_posix()
    file_name = file_name or Path(file_path).name

    # 1) 解析文档：PDF/Office 走 MinerU 在线解析，要等几秒到几十秒（全流程最慢的一步）
    await _emit(on_progress, "parse", "running", f"正在解析文档：{file_name}")
    documents = await aload_document(file_path)
    await _emit(
        on_progress,
        "parse",
        "done",
        f"解析完成，共得到 {len(documents)} 个文档块",
        percent=STEP_PERCENT["parse"],
    )

    # 2) 切分文档：纯 CPU 计算，同步调用（沿用项目既有实现，不做 to_thread 包装）
    chunks = split_docs(documents)
    logger.info(f"{source} 共切分为 {len(chunks)} 个 chunk")
    await _emit(
        on_progress,
        "split",
        "done",
        f"切分完成，共 {len(chunks)} 个 chunk",
        percent=STEP_PERCENT["split"],
    )

    texts = [chunk.page_content for chunk in chunks]
    if not texts:
        # 空文件 / 扫描件没识别出内容：直接报错，不要让"0 个 chunk 的文档"进库
        raise ValueError("文档解析后没有可入库的内容（可能是空文件或解析失败）")

    # 3) 向量化：OpenAIEmbeddings 原生异步接口，分批发送
    vectors: list[list[float]] = []
    for start in range(0, len(texts), embed_batch_size):
        batch = texts[start : start + embed_batch_size]
        vectors.extend(await embedding_model.aembed_documents(batch))
        finished = len(vectors) >= len(texts)
        await _emit(
            on_progress,
            "embed",
            "done" if finished else "running",
            f"已向量化 {len(vectors)}/{len(texts)} 个 chunk",
            percent=STEP_PERCENT["embed"] if finished else None,
        )

    # 4) 组装写入数据：metadata 里补上文档级信息，检索命中时能回溯到来源与分类
    data = [
        {
            "id": f"{doc_id}_{i}",  # 字符串主键 = 文档编号 + chunk 序号
            "vector": vectors[i],
            "text": texts[i],
            "source": source,
            "metadata": {
                **chunks[i].metadata,
                # 显式覆盖 loader 写进来的 source：它记的是"当时解析的那个文件"，
                # 上传链路里那是 .part 临时名字；这里统一成最终落盘的相对路径，
                # 检索命中时才对得上（assemble_node 会把整个 metadata 拼进上下文）
                "source": source,
                "doc_id": doc_id,
                "file_name": file_name,
                "category": category,
                "chunk_index": i,
            },
        }
        for i in range(len(texts))
    ]

    # 5) 写入 Milvus：AsyncMilvusClient 原生异步（内部会确保集合存在并 flush）
    await upsertToMilvus(data)
    await _emit(
        on_progress,
        "write",
        "done",
        f"已写入向量库，共 {len(data)} 个 chunk",
        percent=STEP_PERCENT["write"],
    )

    return len(chunks)


async def upload_new_file(file_path: str) -> int:
    """把单个文件入到向量库的最简用法（脚本 / 冒烟测试用）。

    正式上传链路走 services.document_service——那边还会登记文档台账、发进度事件、
    删掉被覆盖文档的旧 chunk。这里只做"内容入库"这一件事。
    """
    return await ingest_file(file_path, doc_id=uuid.uuid4().hex)


async def retrieve_from_vector_db(query: str, limit: int = 10) -> list[dict]:
    # 5) 检索：先把 query 异步向量化，再异步 search
    query_vector = await embedding_model.aembed_query(query)
    retrieve_chunks = await retrieve(query_vector, limit=limit)
    _print_retrieve_chunks(retrieve_chunks)
    return retrieve_chunks


async def main():
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s:%(name)s:%(lineno)d:%(message)s"
    )
    await create_rag_db()
    await upload_new_file("assets/demo_txt_1.txt")


if __name__ == "__main__":
    asyncio.run(main())
