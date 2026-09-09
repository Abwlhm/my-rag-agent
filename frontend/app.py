"""
app.py —— Gradio 前端：交互式聊天界面

整个界面只有一块 Chatbox 加一个输入框（由 gr.ChatInterface 自动生成）。

工作原理（关键：stream_chat 是一个"生成器"函数）：
    1. 用户在页面输入消息 -> Gradio 调用 stream_chat(message, history)
    2. stream_chat 用 httpx 向后端 FastAPI 发起"流式 POST"请求
    3. 每收到一个 SSE 事件（一段回答），就把文本追加到已累积内容上，
       并用 yield 交给 Gradio -> 界面立刻刷新一次
    4. 因此模型吐一个字/一句话，界面就更新一次，形成"打字机"效果

本文件不包含任何 Agent / LLM 逻辑，纯粹是前端，全部问答走后端接口。
"""
import json

import gradio as gr
import httpx

# 后端 FastAPI 服务地址（需要先启动 backend）
BACKEND_URL = "http://127.0.0.1:8000/api/chat/stream"


def stream_chat(message: str, history: list[dict]):
    """Gradio 回调：生成聊天回复。

    参数:
        message: 用户刚输入的一句话（尚未进入 history）
        history: 此前所有对话，OpenAI 风格：
                 [{"role": "user", "content": "..."},
                  {"role": "assistant", "content": "..."}, ...]

    产出:
        每次 yield 当前完整的回答文本，Gradio 会增量刷新显示。
    """
    # 1) 把"当前问题 + 历史"打包，发给后端
    payload = {"query": message, "history": history or []}

    # 2) 向后端发起流式请求（服务端到服务端，不涉及浏览器跨域）
    try:
        with httpx.stream("POST", BACKEND_URL, json=payload, timeout=300) as resp:
            resp.raise_for_status()          # 状态码不是 2xx 会抛异常

            # 3) 逐行解析 SSE 流：每行形如  data: {json}
            answer = ""                      # 累积本次回答
            for line in resp.iter_lines():
                # print(line)  # Debug: 打印每行 SSE 文本
                if not line or not line.startswith("data: "):
                    continue                 # 跳过空行 / 心跳等无关行

                data = json.loads(line[len("data: "):])   # 取出 JSON 部分
                kind = data.get("type")

                if kind == "content":
                    answer += data["text"]               # 追加一段文本
                    yield answer                          # 刷新界面一次
                elif kind == "error":
                    answer += f"\n\n[后端出错] {data.get('message', '未知错误')}"
                    yield answer
                elif kind == "done":
                    break                                 # 回答结束，退出
    except Exception as exc:
        # 网络/后端连不上等异常：把错误展示给用户而不是静默失败
        yield f"[请求失败] {exc}"


# ---------- 构建并启动界面 ----------
demo = gr.ChatInterface(
    fn=stream_chat,
    title="对话 Agent 原型",
    description="Gradio(前端) ➜ FastAPI(SSE) ➜ Agent(create_agent) ➜ DeepSeek\n"
                "说明：先启动后端 (uvicorn backend_api.main:app --port 8000)，再运行本文件。",
)

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860)
