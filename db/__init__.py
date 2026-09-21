# db：数据存储层——项目用到的两个数据库的访问代码都集中在这里
# - postgres/：连接池与 checkpointer（基础设施）、会话查询、文档台账表
# - milvus/  ：向量库客户端、库/集合准备、chunk 级增删查
# 依赖方向：上层（services / agent_core / rag_component）依赖本包，本包只依赖
# psycopg / pymilvus，**绝不反向 import 上层**。
