# services：应用服务层（与 Web 框架无关的用例编排，Web 层唯一依赖的一层）
# - chat_service：流式问答 / 会话列表 / 历史消息 / 删除会话 / 关闭 Postgres 连接池
# - document_service：文档上传 / 入库 / 列表 / 删除 / 关闭 Milvus 客户端
