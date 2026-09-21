"""db 层拆分后的冒烟测试（可重复执行；依赖本机 PostgreSQL + DeepSeek）。

覆盖拆分后的每一条链路：
    1. 依赖方向：db 层不反向 import 上层（模块开头的导入顺序即检查）；
    2. db.postgres.sessions.list_threads()：建池 + 幂等建表 + 原生 SQL；
    3. agent_core.rag_agent.get_graph()：用 db 层提供的 checkpointer 编译图；
    4. chat_service 门面：一轮真实流式问答（问候语走"直接回答"分支，不依赖 Milvus /
       重排）→ 读历史 → 出现在会话列表 → 删除 → 确认清空与移除；
    5. chat_service.aclose()：与 FastAPI shutdown 相同的收尾路径。

运行方式（项目根目录）：
    & "D:\\Python\\Python314\\python.exe" -m test.persistence_check

注意：Windows 上 psycopg(异步) 必须用 SelectorEventLoop（脚本末尾已处理）。
"""

import asyncio
import sys

# 先导入 db 层，随后立刻做依赖方向检查（必须发生在导入上层模块之前）
from db.postgres import connection
from db.postgres import sessions

# db 层只应依赖 pymilvus / psycopg：一旦它 import 了下面任何一个包，说明方向反了
_UPPER_LAYERS = ("agent_core", "services", "rag_component", "backend_api")
_leaked = [m for m in sys.modules if m.split(".")[0] in _UPPER_LAYERS]
assert not _leaked, f"db 层反向依赖了上层：{_leaked}"

# 正常业务方向：services 依赖 agent_core 与 db 层（E402：上面的检查要求它排在后面）
from services import chat_service  # noqa: E402

# 顺带确认 FastAPI 入口（chat_service 的唯一调用方）的导入链未受影响
import backend_api.main  # noqa: E402,F401


async def main() -> None:
    thread_id = "persistence-smoke-0001"

    # 0) 清掉可能残留的旧测试会话，保证脚本可重复执行
    await sessions.delete_thread(thread_id)

    # 1) db 层直连：列出会话（同时验证建池 + setup() 幂等建表）
    await sessions.list_threads()
    print("[1] sessions.list_threads() 可用（连接池 / checkpointer 初始化成功）")

    # 2) 触发图编译：对不存在的 thread 读历史应为空列表
    #    （这一步会让 rag_agent.get_graph() 调用 connection.get_checkpointer()）
    assert await chat_service.get_history(thread_id) == []
    print("[2] get_graph() 编译成功（新 thread 的历史为空，符合预期）")

    # 3) 真实走一轮问答：问候语命中规则、走"直接回答"分支（不碰 Milvus / 重排），
    #    但完整经过 condense → route → direct → llm 并把消息写回 checkpointer
    print("[3] 流式问答（你好）...", end="", flush=True)
    pieces: list[str] = []
    async for text in chat_service.get_answer_stream("你好", thread_id):
        pieces.append(text)
    answer = "".join(pieces)
    assert answer.strip(), "模型没有返回任何内容"
    print(f"收到 {len(answer)} 字符：{answer[:50]!r}")

    # 4) 历史接口：应看到 [user, assistant] 两条（system 已剔除）
    history = await chat_service.get_history(thread_id)
    roles = [m["role"] for m in history]
    assert roles == ["user", "assistant"], f"历史角色序列不符合预期：{roles}"
    assert history[0]["content"] == "你好", f"第一条不是用户问题：{history[0]!r}"
    print(f"[4] get_history 返回 {len(history)} 条，角色 = {roles}")

    # 5) 新会话应出现在会话列表里（验证 list_threads 的聚合查询没被改坏）
    ids = [row["thread_id"] for row in await sessions.list_threads()]
    assert thread_id in ids, "新会话未出现在会话列表中"
    print("[5] 新会话已出现在 list_threads 结果里")

    # 6) 删除：历史清空、列表移除（接口幂等）
    await chat_service.delete_thread(thread_id)
    assert await chat_service.get_history(thread_id) == [], "删除后仍能读到历史"
    ids = [row["thread_id"] for row in await sessions.list_threads()]
    assert thread_id not in ids, "删除后仍出现在会话列表里"
    print("[6] delete_thread 生效：历史为空且已从列表移除")

    print("全部检查通过")


async def _run() -> None:
    try:
        await main()
    finally:
        # 7) 收尾：走与 FastAPI shutdown 相同的路径释放连接池
        await chat_service.aclose()
        print("[7] chat_service.aclose() 完成：连接池已释放")


if __name__ == "__main__":
    # Windows 上 psycopg(异步) 与默认 ProactorEventLoop 不兼容，必须 SelectorEventLoop，
    # 与 rag_agent.py 的主脚本写法保持一致
    asyncio.run(_run(), loop_factory=asyncio.SelectorEventLoop)
