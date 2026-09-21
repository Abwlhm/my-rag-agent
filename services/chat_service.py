"""
chat_service.py —— 对话会话的应用服务（Web 层唯一依赖的对话入口）

位置说明：本模块原先叫 agent_core/chat_agent.py，但它的职责是“用例门面”——
把 agent_core.rag_agent 的图与 db 层的会话查询组装成 Web 需要的几个函数，
自身不含 Agent 能力，故迁到 services/，与 document_service 并列。

对外提供 5 个函数：
    get_answer_stream(query, thread_id)  流式问答（多轮记忆由服务端维护）
    list_threads()                       列出所有历史会话（读 PostgreSQL）
    get_history(thread_id)               读取某个会话的聊天记录
    delete_thread(thread_id)             删除某个会话的全部持久化数据
    aclose()                             进程退出时释放数据库连接池

这样 FastAPI（后端接口）不需要关心 LLM / LangGraph / 数据库细节，
只需要调用这几个函数。多轮对话的"历史"由 checkpointer 按 thread_id
在 PostgreSQL 里读写，前端只负责生成并透传 thread_id。
"""

from langchain_core.messages import HumanMessage

# 按职责分开导入：Agent 相关（图、历史）来自 rag_agent；
# 数据库相关（会话列表 / 删除）已下沉到 db 层（db/postgres/sessions.py）
from agent_core.rag_agent import aclose_graph, aget_history, ask_stream
from db.postgres import sessions


async def get_answer_stream(query: str, thread_id: str | None = None):
    """流式生成回答文本。

    参数:
        query:     用户刚输入的最新一句话
        thread_id: 会话编号（前端生成并透传）；缺省时自动生成 uuid4，
                   等价于"无记忆"的单轮问答（方便 curl 调试）

    产出:
        逐段 yield 回答文本（供 FastAPI 转发为 SSE）
    """
    async for part in ask_stream(query, thread_id):
        yield part


async def list_threads() -> list[dict]:
    """列出所有历史会话（含最近活跃时间），按最近活跃倒序（读 db 层）。"""
    return await sessions.list_threads()


async def get_history(thread_id: str) -> list[dict]:
    """读取某个会话的聊天记录，转成前端友好的 [{"role", "content"}] 形式。

    - 已剔除 system 提示词；role 只会是 "user" 或 "assistant"；
    - 线程不存在时返回空列表；
    - 某一轮若在模型报错前中断，历史里可能残留一条没有回复的 user 消息，
      属正常现象（流式接口的 error 事件会告知前端）。
    """
    messages = await aget_history(thread_id)
    result: list[dict] = []
    for message in messages:
        result.append(
            {
                "role": "user" if isinstance(message, HumanMessage) else "assistant",
                "content": (
                    message.content
                    if isinstance(message.content, str)
                    else str(message.content)
                ),
            }
        )
    return result


async def delete_thread(thread_id: str) -> None:
    """删除某个会话的持久化数据（checkpoints / blobs / writes 三张表）。"""
    await sessions.delete_thread(thread_id)


async def aclose() -> None:
    """释放 Postgres 连接池（FastAPI shutdown 时调用）。"""
    await aclose_graph()
