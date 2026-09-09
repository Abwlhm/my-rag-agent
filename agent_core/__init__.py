# agent_core：与 Web 框架无关的"对话 Agent"核心逻辑包
# - llm_client：参考 create_agent.py 构造 LLM / Agent，并提供流式产出
# - chat_agent：整理历史对话与最新问题，调用 llm_client
