"""
main.py —— FastAPI 后端：把"对话 Agent"封装成一个流式问答接口

对外接口：
    POST /api/chat/stream
        请求体: {"query": "用户提问", "history": [{"role": ..., "content": ...}, ...]}
        响应体: 一个 SSE(Server-Sent Events) 文本流，每个事件一行：

        data: {"type": "content", "text": "回答的一段文本"}\n\n   <- 反复出现
        data: {"type": "done"}\n\n                                <- 回答结束
        （出错时会出现 data: {"type": "error", "message": "..."}）

SSE 的优势：接口一收到模型第一段输出就能立刻推给调用方，
从而在 Gradio 前端实现"逐字打字机"效果。
"""
import json

from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from agent_core import chat_agent

app = FastAPI(
    title="对话 Agent 流式问答接口",
    description="前端(Gradio) -> 本接口(SSE) -> Agent(create_agent) -> DeepSeek",
)


# ---------- 请求体数据结构 ----------
class ChatRequest(BaseModel):
    """一次问答请求：最新问题 + 此前对话历史。"""
    query: str = Field(description="用户最新的一句话")
    history: list[dict] = Field(
        default_factory=list,
        description="此前对话，OpenAI 风格消息列表，如 [{'role':'user','content':'...'}]",
    )


# ---------- 流式问答接口 ----------
@app.post("/api/chat/stream")
async def chat_stream(req: ChatRequest):
    """核心接口：返回一个 SSE 流，把 Agent 的回答一段一段推给调用方。"""

    async def event_generator():
        """内部生成器：被 StreamingResponse 包装，异步逐段产出 SSE 文本。"""
        try:
            # 逐段取得 Agent 的回答文本（见 agent_core/chat_agent.py）
            async for text in chat_agent.get_answer_stream(req.query, req.history):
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
