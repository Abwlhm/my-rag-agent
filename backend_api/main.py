"""
main.py —— FastAPI 后端：把"对话 Agent"封装成一组会话/问答接口

对外接口：
    POST /api/chat/stream
        请求体: {"query": "用户提问", "thread_id": "会话编号（可选）"}
        响应体: 一个 SSE(Server-Sent Events) 文本流，每个事件一行：

        data: {"type": "content", "text": "回答的一段文本"}\n\n   <- 反复出现
        data: {"type": "done"}\n\n                                <- 回答结束
        （出错时会出现 data: {"type": "error", "message": "..."}）

    GET /api/sessions                      列出所有历史会话（按最近活跃倒序）
    GET /api/sessions/{thread_id}/messages 读取某个会话的聊天记录
    DELETE /api/sessions/{thread_id}       删除某个会话（含数据库里的全部数据）

知识库文档接口（文档内容 → Milvus 向量库，文档台账 → PostgreSQL）：
    POST   /api/documents/upload             multipart 上传 + SSE 进度流
        进度: data: {"type":"progress","step":"save|parse|split|embed|write",
                     "status":"running|done","message":"...","percent":30}
        成功: data: {"type":"done","document":{...}}
        失败: data: {"type":"error","message":"..."}
        （类型 / 分类非法这类"返回流之前就能发现"的错误，是 400 + {"detail":"..."}）
    GET    /api/documents                    列出已入库文档（读台账，最近更新倒序）
    GET    /api/documents/categories         已有分类（前端 datalist 候选）
    DELETE /api/documents/{doc_id}           删除文档：清 Milvus chunk + 删台账行（幂等）

SSE 的优势：接口一收到模型第一段输出就能立刻推给调用方，
从而在 React 前端实现"逐字打字机"效果（上传进度用的是同一套 SSE 思路）。

记忆说明：多轮对话历史不再由前端携带，而是由服务端 checkpointer 按
thread_id 存进 PostgreSQL；前端只负责生成并透传 thread_id。
"""
import json
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from services import chat_service
from services import document_service

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用生命周期钩子：进程退出时释放 Postgres 连接池与 Milvus 客户端。

    Milvus 客户端的关闭由 document_service 转发（API 层不必认识 Milvus）。
    """
    yield
    await chat_service.aclose()
    await document_service.aclose()


app = FastAPI(
    title="对话 Agent 接口",
    description=(
        "前端(React) -> 本接口(SSE/JSON) -> Agent(LangGraph) -> DeepSeek；"
        "会话与记忆存 PostgreSQL，知识库 chunk 存 Milvus，文档台账存 PostgreSQL"
    ),
    lifespan=lifespan,
)


# ---------- 请求体数据结构 ----------
class ChatRequest(BaseModel):
    """一次问答请求：最新问题 + 会话编号。

    注意：多轮对话的"历史"不再由前端携带，而是由服务端 checkpointer
    按 thread_id 从 PostgreSQL 读写（前端只负责生成并透传 thread_id）。
    """
    query: str = Field(description="用户最新的输入内容")
    thread_id: str | None = Field(
        default=None,
        description=(
            "会话编号；不传时后端自动生成 uuid4，"
            "等价于无记忆的单轮问答（方便 curl 调试）"
        ),
    )


# ---------- 流式问答接口 ----------
@app.post("/api/chat/stream")
async def chat_stream(req: ChatRequest):
    """核心接口：返回一个 SSE 流，把 Agent 的回答一段一段推给调用方。"""

    async def event_generator():
        """内部生成器：被 StreamingResponse 包装，异步逐段产出 SSE 文本。"""
        try:
            # 逐段取得 Agent 的回答文本（见 services/chat_service.py）
            async for text in chat_service.get_answer_stream(req.query, req.thread_id):
                # 包成 JSON 事件，ensure_ascii=False 保证中文不转义
                event = {"type": "content", "text": text}
                yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
        except Exception as exc:
            # 任何异常都在流内告知前端，避免前端一直傻等
            event = {"type": "error", "message": str(exc)}
            yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
        finally:
            # 通知前端：流结束
            yield "data: " + json.dumps({"type": "done"}) + "\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",      # 不允许缓存，保证实时
            "X-Accel-Buffering": "no",        # 关闭代理缓冲（否则不会逐字到达）
        },
    )


# ---------- 会话管理接口 ----------
@app.get("/api/sessions")
async def list_sessions():
    """列出所有历史会话（直接读 PostgreSQL 的 checkpoints 表），按最近活跃倒序。

    返回: {"sessions": [{"thread_id": "...", "updated_at": "2026-..."}, ...]}
    """
    sessions = await chat_service.list_threads()
    return {"sessions": sessions}


@app.get("/api/sessions/{thread_id}/messages")
async def get_session_messages(thread_id: str):
    """读取某个会话的聊天记录（不含 system 提示词）。

    返回: {"thread_id": "...", "messages": [{"role": "user"|"assistant", "content": "..."}, ...]}
    """
    messages = await chat_service.get_history(thread_id)
    return {"thread_id": thread_id, "messages": messages}


@app.delete("/api/sessions/{thread_id}")
async def delete_session(thread_id: str):
    """删除某个会话：清空该 thread_id 在 checkpoints 等三张表里的全部数据。

    设计为幂等：会话不存在时同样返回成功。
    """
    await chat_service.delete_thread(thread_id)
    return {"ok": True}


# ---------- 知识库文档接口 ----------
def _sse(payload: dict) -> str:
    """把一条事件编码成 SSE 文本。

    ensure_ascii=False：中文不转义，方便直接看日志；
    default=str：台账里的 created_at / updated_at 是 datetime，序列化成 ISO 字符串。
    """
    return f"data: {json.dumps(payload, ensure_ascii=False, default=str)}\n\n"


async def _iter_upload(upload: UploadFile) -> AsyncIterator[bytes]:
    """把 Starlette 的 UploadFile 适配成"异步字节块迭代器"。

    显式写"读-产出"循环，而不是依赖某个版本的 UploadFile 恰好支持 async for。
    """
    while True:
        chunk = await upload.read(document_service.WRITE_CHUNK_SIZE)
        if not chunk:
            return
        yield chunk


@app.post("/api/documents/upload")
async def upload_document(
    file: UploadFile = File(description="要入库的文档（PDF/DOCX/PPTX/TXT/MD…）"),
    file_name: str = Form(default="", description="文件名；留空则用上传时的原始文件名"),
    category: str = Form(default="", description="分类（可留空 → 直接放 assets 根目录）"),
):
    """上传并入库一个文档：返回 SSE 流，实时汇报各阶段进度。

    事件格式（每行一条 `data: {...}`）：
        {"type": "progress", "step": "save|parse|split|embed|write",
         "status": "running|done", "message": "...", "percent": 30}
        {"type": "done",  "document": {...}}   ← 成功（同时带回台账里的最终状态）
        {"type": "error", "message": "..."}    ← 失败

    为什么体积超限也走 error 事件而不是 400：
        SSE 的响应头在开始流式输出时就发出去了，中途发现的错误没法再改状态码。
        所以"能在返回流之前发现"的错误（类型不支持、分类非法）用 400 + JSON，
        "只能在写盘过程中发现"的错误（超过 50MB、文件为空）用 SSE error 事件。
    """
    # 前置校验：类型白名单、文件名/分类合法性、落盘路径都在这算好
    try:
        plan = document_service.plan_upload(
            file_name=file_name or (file.filename or ""),
            category=category,
        )
    except document_service.UploadError as exc:
        return JSONResponse(status_code=400, content={"detail": str(exc)})

    async def event_generator():
        try:
            # 首次使用文档接口时懒加载 Milvus 库/集合与台账表
            await document_service.ensure_backend()

            # 1) 收文件（边收边做 50MB 限流）
            yield _sse(
                {
                    "type": "progress",
                    "step": "save",
                    "status": "running",
                    "message": f"正在接收文件：{plan.file_name}",
                }
            )
            file_size = await document_service.save_upload(_iter_upload(file), plan)
            # 字节数换成好读的单位（小文件别显示成 0.00 MB）
            size_text = (
                f"{file_size / 1024:.1f} KB"
                if file_size < 1024 * 1024
                else f"{file_size / 1024 / 1024:.2f} MB"
            )
            yield _sse(
                {
                    "type": "progress",
                    "step": "save",
                    "status": "done",
                    "message": f"文件已接收（{size_text}）",
                    "percent": document_service.STEP_PERCENT["save"],
                }
            )

            # 2) 交给业务层：登记台账 → 删旧 chunk → 解析/切分/向量化/写入 → 改名收尾
            async for event in document_service.ingest(plan, file_size=file_size):
                yield _sse(event)
        except document_service.UploadError as exc:
            # 可预期的错误（超限、空文件…）：消息本身就是给用户看的提示
            yield _sse({"type": "error", "message": str(exc)})
        except Exception as exc:
            logger.exception("文档入库失败")
            yield _sse({"type": "error", "message": f"入库失败：{exc}"})
        finally:
            await file.close()  # 释放 Starlette 为上传临时落盘的文件句柄

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/api/documents")
async def list_documents():
    """文档列表：台账里登记过的全部文档（最近更新的排前面）。

    返回: {"documents": [{id, file_name, category, source, file_size, chunk_count,
                          status, error, created_at, updated_at}, ...]}
    """
    await document_service.ensure_backend()
    return {"documents": await document_service.list_documents()}


@app.get("/api/documents/categories")
async def list_categories():
    """已有分类（去重升序），前端"提交入库"页的分类输入框用它做候选。

    注意：路由必须排在 /api/documents/{doc_id} 之前，否则 categories 会被当成文档编号。
    """
    await document_service.ensure_backend()
    return {"categories": await document_service.list_categories()}


@app.delete("/api/documents/{doc_id}")
async def delete_document(doc_id: str):
    """删除文档：清掉它在 Milvus 里的全部 chunk，并删除台账行（幂等）。

    返回: {"ok": true, "deleted_chunks": 12, "file_name": "xx.pdf"}
    """
    await document_service.ensure_backend()
    return await document_service.delete_document(doc_id)


# ---------- 本地启动（也可以直接用命令行 uvicorn 启动） ----------
if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "backend_api.main:app",
        host="127.0.0.1",
        port=8000,
        reload=False,
        loop="asyncio:SelectorEventLoop",
    )
