import asyncio
import os

from langchain.chat_models import init_chat_model
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from rich import print as rprint
from dotenv import load_dotenv

load_dotenv()

DB_URL="postgresql://postgres:zhddrssw1@localhost:5432/agent_db"

llm = init_chat_model(
    model=os.getenv("DeepSeek_MODEL"),
    model_provider="deepseek",
    api_key=os.getenv("DeepSeek_API_KEY"),
    base_url=os.getenv("DeepSeek_BASE_URL"),
    temperature=0.7,
    reasoning_effort="low",
    configurable_fields=("extra_body",),
    model_kwargs={"tools": []},
    extra_body={"enable_thinking": False}
)

async def chat(input: str, thread_id: str):
    async with AsyncPostgresSaver.from_conn_string(DB_URL) as checkpointer:

        await checkpointer.setup()

        agent = create_agent(
            model=llm,
            tools=[],
            system_prompt="你是专业助手",
            checkpointer=checkpointer
        )

        config={"configurable":{"thread_id":thread_id}}

        async for chunk in agent.astream(input = {"messages":[{"role":"user","content":input}]}, config=config, stream_mode="messages", version="v1"):
            print(chunk[0].content, end="", flush=True)

if __name__ == "__main__":
    input_text = "请介绍一下马斯克"
    thread_id = "thread_01"

    asyncio.run(chat(input_text, thread_id), loop_factory=asyncio.SelectorEventLoop)
    print("DONE!")