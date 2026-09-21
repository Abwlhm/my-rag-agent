# PostgreSQL 相关代码（按职责分工）
# - connection：连接池 + LangGraph checkpointer（懒加载单例）
# - sessions  ：会话（thread）维度的查询与删除（读 checkpoints 表）
# - documents ：文档台账表（documents）的增删改查
