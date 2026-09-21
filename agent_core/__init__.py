# agent_core：与 Web 框架无关的"对话 Agent"核心逻辑包
# - llm_client：LLM / 路由模型的构造（DeepSeek 官方 API）
# - rag_agent：LangGraph 图（condense → route → retrieve/rerank → 回答）与记忆读写
# 说明：对 Web 暴露的用例门面已迁到 services/chat_service.py，本包只保留 Agent 能力本身（模型 + 图）。
