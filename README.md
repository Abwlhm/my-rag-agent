# 对话 Agent 原型（Gradio + FastAPI + LangChain/LangGraph）

前后端分离的流式对话 Agent 原型：

```
浏览器 ── Gradio 界面(frontend) ──HTTP/SSE──> FastAPI 接口(backend) ──> Agent(agent_core) ──> DeepSeek
```

- `agent_core/llm_client.py`：参考 `create_agent.py`，用 `init_chat_model` + `create_agent` 构造 Agent，提供流式产出。
- `agent_core/chat_agent.py`：整理历史消息 + 最新提问，调用 llm_client。
- `backend_api/main.py`：FastAPI，`POST /api/chat/stream` 用 **SSE** 推送回答。
- `frontend/app.py`：Gradio 聊天界面，用 httpx 拉取后端 SSE 流并增量渲染（打字机效果）。

## 运行前提

- 根目录 `.env` 已配置 `DeepSeek_MODEL / DeepSeek_API_KEY / DeepSeek_BASE_URL`（与 `create_agent.py` 共用）。
- 依赖已安装（`fastapi / uvicorn / gradio / httpx / langchain / langchain-deepseek / langgraph / python-dotenv`），缺什么装什么：
  `pip install -r requirements.txt`

## 启动步骤（两个终端）

终端 1 —— 启动后端（默认 8000 端口）：
```
python -m uvicorn backend_api.main:app --host 127.0.0.1 --port 8000 --loop asyncio:SelectorEventLoop
```

终端 2 —— 启动 Gradio 前端（默认 7860 端口）：
```
python frontend/app.py
```

浏览器打开 http://127.0.0.1:7860 即可对话。

## 单独验证后端流式接口（不依赖界面）

```
curl -N -X POST http://127.0.0.1:8000/api/chat/stream ^
  -H "Content-Type: application/json" ^
  -d "{\"query\":\"你好\",\"history\":[]}"
```

应看到一行行 `data: {"type": "content", "text": "..."}`，最后以 `data: {"type":"done"}` 结束。

## SSE 事件格式

| type | 含义 |
|---|---|
| `content` | 一段回答文本，字段 `text` |
| `error`   | 出错信息，字段 `message` |
| `done`    | 回答结束 |

## 备注

- 本原型刻意**不启用记忆持久化**（create_agent.py 用的是 Postgres checkpointer）：每轮请求都携带完整历史，Agent 每次做无状态推理，代码最简单、便于并发。
- 模型/角色设定集中在 `agent_core/llm_client.py` 的 `create_agent(system_prompt=...)` 处修改。
