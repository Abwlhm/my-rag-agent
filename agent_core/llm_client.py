"""
llm_client.py —— LLM / Agent 构造与流式调用

本文件尽量参考 create_agent.py 的写法：
    1. init_chat_model(...) 构造 DeepSeek 模型（读取 .env 配置）
    2. create_agent(...)    构造一个最简单的 Agent（无工具、无持久化）
    3. agent.astream(..., stream_mode="messages") 逐块拿到回答文本

和 create_agent.py 的区别：
    - 去掉了 Postgres 记忆（checkpointer），使原型尽可能简单。
    - 多轮上下文由调用方把"完整历史"作为 messages 传进来即可，
      因此 create_agent 每次调用都是无状态的一次推理，便于 Web 并发。
"""
import os

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model

# 读取项目根目录 .env 中的密钥/地址配置
load_dotenv()

# ---------- 模型构造：与 create_agent.py 保持一致 ----------
llm = init_chat_model(
    model=os.getenv("DeepSeek_MODEL"),
    model_provider="deepseek",
    api_key=os.getenv("DeepSeek_API_KEY"),
    base_url=os.getenv("DeepSeek_BASE_URL"),
    temperature=0.7,
    reasoning_effort="low",
    configurable_fields=("extra_body",),
    model_kwargs={"tools": []},
    extra_body={"enable_thinking": False},  # 关闭 DeepSeek 深度思考，让输出更简单直接
)

# ---------- Agent 构造 ----------
# 原型阶段不加工具，也不用 checkpointer；
# 系统提示词在这里统一配置（create_agent 会自动把它加进消息里）。
agent = create_agent(
    model=llm,
    tools=[],
    system_prompt="你是专业助手",  # 想换角色设定改这里即可
)


async def ask_stream(messages: list[dict]):
    """把一组对话消息喂给 Agent，流式产出回答文本。

    参数 messages 是 OpenAI 风格的消息列表，例如：
        [
            {"role": "user", "content": "你好"},
            {"role": "assistant", "content": "你好！有什么可以帮你？"},
            {"role": "user", "content": "介绍一下你自己"},
        ]

    用法：async for 一段一段地取：
        async for text in ask_stream(messages):
            print(text, end="")
    """
    # stream_mode="messages"：会按"新生成的每条消息"逐个吐出 chunk
    async for chunk in agent.astream(
        {"messages": messages},
        stream_mode="messages",
        version="v1",
    ):
        # 每个 chunk 形如 (消息片段, 元数据)；取 .content 就是要追加的文本
        content = chunk[0].content
        if content:      # 跳过空片段
            yield content
