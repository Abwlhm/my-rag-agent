"""
chat_agent.py —— 对话 Agent 的业务封装

对外只提供一个函数 get_answer_stream(query, history)：
    把"最新提问 + 历史对话"整理成 Agent 需要的消息格式，
    再交给 llm_client.ask_stream 一段段取回答。

这样一来，FastAPI（后端接口）和 Gradio（前端界面）
都不需要关心 LLM / Agent 的细节，只需要调用本函数。
"""

from agent_core.rag_agent import ask_stream

async def get_answer_stream(query: str, history: list[dict]):
    """根据最新提问与历史对话，流式生成回答文本。

    参数:
        query:   用户刚输入的最新一句话（不含在 history 里）
        history: 此前的对话消息列表，OpenAI 风格，例如
                 [{"role": "user", "content": "..."},
                  {"role": "assistant", "content": "..."}]

    产出:
        逐段 yield 回答文本（供 FastAPI 转发为 SSE / Gradio 增量显示）
    """
    # 1) 组消息：历史对话 + 最新提问
    #    系统提示词已由 create_agent 内部处理，这里不用再拼 system。
    # messages = list(history or []) + [{"role": "user", "content": query}]

    # 2) 交给 llm_client，逐段转发
    async for part in ask_stream(query):
        yield part
