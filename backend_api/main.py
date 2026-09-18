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

SSE 的优势：接口一收到模型第一段输出就能立刻推给调用方，
从而在 React 前端实现"逐字打字机"效果。

记忆说明：多轮对话历史不再由前端携带，而是由服务端 checkpointer 按
thread_id 存进 PostgreSQL；前端只负责生成并透传 thread_id。
"""
import json
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from agent_core import chat_agent


@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用生命周期钩子：进程退出时释放 Postgres 连接池。"""
    yield
    await chat_agent.aclose()


app = FastAPI(
    title="对话 Agent 接口",
    description="前端(React) -> 本接口(SSE/JSON) -> Agent(LangGraph) -> DeepSeek；会话与记忆存 PostgreSQL",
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
            # 逐段取得 Agent 的回答文本（见 agent_core/chat_agent.py）
            async for text in chat_agent.get_answer_stream(req.query, req.thread_id):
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
    sessions = await chat_agent.list_threads()
    return {"sessions": sessions}


@app.get("/api/sessions/{thread_id}/messages")
async def get_session_messages(thread_id: str):
    """读取某个会话的聊天记录（不含 system 提示词）。

    返回: {"thread_id": "...", "messages": [{"role": "user"|"assistant", "content": "..."}, ...]}
    """
    messages = await chat_agent.get_history(thread_id)
    return {"thread_id": thread_id, "messages": messages}


@app.delete("/api/sessions/{thread_id}")
async def delete_session(thread_id: str):
    """删除某个会话：清空该 thread_id 在 checkpoints 等三张表里的全部数据。

    设计为幂等：会话不存在时同样返回成功。
    """
    await chat_agent.delete_thread(thread_id)
    return {"ok": True}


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
