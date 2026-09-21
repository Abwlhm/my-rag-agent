"""constants.py —— 跨层共享的常量（不属于任何单一层次的业务逻辑）

为什么单独放在顶层：
    STEP_PERCENT 同时被下面三处使用——
        rag_component/pipeline.py     生成 parse / split / embed / write 四个阶段的百分比
        services/document_service.py  取 save 步骤的百分比
        backend_api/main.py           取 "save" 的值（前端进度条用）
    若把它定义在其中任何一层，都会让另一层产生"反向依赖"（例如把常量放进 services，
    rag_component 就得 import services）。放在顶层后依赖方向保持单向：
        backend_api / services / rag_component  →  constants（constants 谁都不依赖）

注意：这些数值属于"前端进度协议"的一部分，改动会影响进度条的观感，请勿随意调整。
"""

# 各阶段完成时的总进度百分比
STEP_PERCENT: dict[str, int] = {
    "save": 10,   # 文件接收完成（Web 层做，见 services/document_service.save_upload）
    "parse": 30,  # 文档解析完成
    "split": 50,  # 切分完成
    "embed": 75,  # 向量化完成
    "write": 95,  # 写入向量库完成
    "done": 100,  # 全流程结束
}
