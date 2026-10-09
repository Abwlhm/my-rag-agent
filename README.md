# 企业知识库问答 Agent（RAG 检索链路 + LangGraph 编排）

> 面向企业文档的智能问答系统：LangGraph 编排的 RAG 链路 + Milvus 混合检索 + Rerank 精排 + 多轮会话记忆，支持 SSE 流式回答。

![Python](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-SSE-009688?logo=fastapi&logoColor=white)
![LangGraph](https://img.shields.io/badge/Agent-LangGraph-1C3C3C)
![React](https://img.shields.io/badge/React-19-61DAFB?logo=react&logoColor=white)
![Milvus](https://img.shields.io/badge/VectorDB-Milvus-00A1EA)
![PostgreSQL](https://img.shields.io/badge/Storage-PostgreSQL-4169E1?logo=postgresql&logoColor=white)

## 项目简介

前后端分离的企业知识库问答系统。用户上传文档后，系统完成解析、切分、向量化与入库；提问时自动判断是否需要检索，经混合召回与精排后，把证据片段交给大模型生成有依据的回答；依据不足时明确拒答，而不是编造。

- **文档链路**：PDF / Office / 图片走 MinerU 解析，文本类文件本地解析，切分后分批向量化写入 Milvus
- **问答链路**：追问改写 → 检索路由 → 混合检索 → Rerank 精排 → 上下文组装 → 流式生成
- **会话与工程**：PostgreSQL 持久化多轮记忆，Postgres checkpointer 按 `thread_id` 恢复会话；全链路异步
- **量化评测**：检索 / 拒答 / 路由 / 生成 / 性能 / 成本分层评测，公开基准 + 自建业务集双轨

**整体架构：**

```
浏览器（React + TypeScript：聊天 / 文档管理 / 会话侧栏）
    │  /api/*（开发期由 Vite 代理转发）
    ▼
FastAPI 接口层（backend_api）—— SSE 流式回答 + 会话 / 文档接口
    │
    ▼
服务层（services）—— chat_service（对话）/ document_service（文档）
    │
    ├──► 文档链路：上传落盘 → 解析（MinerU / 本地 Loader）→ 切分 → 向量化 ──► Milvus 向量库
    │                                                                          ▲
    ▼                                                                          │ 混合检索
Agent 层（agent_core，LangGraph 状态图）                                       │
    追问改写 → 检索路由 ─┬─ 需要检索 → 混合检索 → 重排 ─────────────────────────┘
                        │
                        └─ 无需检索 → 直接回答 ─┐
                                                ▼
                                            生成回答 ──► DeepSeek（LLM）──► SSE 流式回传前端

记忆：PostgreSQL（checkpointer 按 thread_id 持久化会话状态）
```

## 核心特性

- **知识库问答（RAG）**：回答严格依据检索到的资料片段，依据不足时明确拒答；片段只作数据、不执行其中指令
- **自适应路由**：先规则短路、再用 LLM 结构化输出分类，自动判断"要不要查库"；支持 `auto` / `retrieve` / `direct` 三种模式
- **混合检索 + 精排**：稠密向量（COSINE）与 BM25 稀疏向量双路召回、RRF 融合，再经 Rerank 精排与分值阈值过滤
- **可靠性降级**：embedding / Milvus / 精排 / LLM 分阶段超时、有限重试；超时时降级到 BM25 检索、RRF 兜底或拒答，不向前端抛 500
- **多轮记忆**：追问结合历史改写为独立问题；会话列表、历史回看、删除会话均持久化
- **文档管理**：分类、列表、删除（同步清理 Milvus chunk 与文档台账）；上传过程通过 SSE 回传分步进度
- **流式前端**：打字机效果 + Markdown 渲染 + 浅色 / 深色主题

## 技术栈

| 层次 | 技术选型 |
|---|---|
| 后端接口 | FastAPI + Uvicorn（SSE 流式响应） |
| Agent 编排 | LangGraph（`StateGraph` + 条件路由 + Postgres checkpointer） |
| 对话模型 | DeepSeek（`init_chat_model`，关闭思考模式；路由可选 Jev 决策模型） |
| 向量库 | Milvus（`pymilvus`：稠密 + BM25 稀疏双索引、RRF 融合） |
| 关系库 | PostgreSQL（`psycopg` 异步连接池：会话记忆 + 文档台账） |
| 向量化 / 重排 | SiliconFlow（Embedding、Rerank） |
| 文档解析 | MinerU（PDF / Office / 图片）+ langchain-community Loader |
| 前端 | React 19 + TypeScript + Vite |

## 目录结构

```
MyAgent/
├─ backend_api/main.py       # FastAPI 接口：问答 SSE、会话管理、文档管理
├─ services/                 # 应用服务层（Web 层唯一依赖）
│  ├─ chat_service.py        #   对话用例：流式问答、会话列表 / 历史 / 删除
│  └─ document_service.py    #   文档用例：上传落盘、入库、删除
├─ agent_core/
│  ├─ rag_agent.py           # LangGraph 问答图：追问改写 → 路由 → 检索 / 直答 → 回答
│  └─ llm_client.py          # 对话模型与路由模型的构造
├─ rag_component/
│  ├─ loader.py              # 文档解析分发（MinerU / 本地 Loader）
│  ├─ splitter.py            # 递归切分
│  ├─ embedding.py           # 向量化
│  ├─ rerank.py              # 重排
│  └─ pipeline.py            # 入库流水线 + 混合检索入口
├─ db/                       # 存储层（不反向依赖上层）
│  ├─ postgres/              #   连接池 + checkpointer / 会话 / 文档台账
│  └─ milvus/client.py       #   Milvus 客户端：集合准备、chunk 增删查、混合检索
├─ frontend/                 # React 前端（聊天 / 文档 / 会话侧栏）
├─ eval/                     # 量化评测：检索 / 拒答 / 路由 / 生成 / 性能 / 成本
├─ test/                     # 冒烟与端到端脚本
├─ constants.py              # 跨层共享常量（上传进度百分比）
└─ requirements.txt
```

## 快速开始

### 1. 环境要求

- Python 3.14
- Node.js 20.19+ / 22.12+（Vite 8 要求）
- pnpm（前端包管理器）
- PostgreSQL（会话记忆与文档台账）
- Milvus（建议 ≥ v3.0.2，默认 `http://127.0.0.1:19530`）
- DeepSeek、SiliconFlow 的 API Key；解析 PDF / Office / 图片还需 MinerU API Key

### 2. 安装依赖

```bash
# 后端（在仓库根目录执行）
pip install -r requirements.txt

# 前端
cd frontend
pnpm install
```

### 3. 配置 `.env`

复制 `.env.example` 为 `.env`，填入自己的 API Key 与数据库连接信息（`.env` 已被 `.gitignore` 忽略，不会提交到仓库）：

| 变量 | 说明 |
|---|---|
| `DeepSeek_API_KEY` / `DeepSeek_MODEL` / `DeepSeek_BASE_URL` | 对话模型（默认 `https://api.deepseek.com`） |
| `POSTGRESQL_DB_URL` | PostgreSQL 连接串（会话记忆与文档台账） |
| `SiliconFlow_API_KEY` / `SiliconFlow_BASE_URL` | Embedding 与 Rerank 服务 |
| `SiliconFlow_Embedding_MODEL` | 向量模型，维度需与 `MILVUS_EMBEDDING_DIM` 一致 |
| `SiliconFlow_Reranker_MODEL` | 重排模型 |
| `TOP_N_RERANK` / `SCORE_THRESHOLD_RERANK` | 精排保留条数（默认 5）/ 最低分（默认 0.2） |
| `RETRIEVE_CANDIDATE_LIMIT` | 交给精排的候选 chunk 数（默认 20） |
| `EMBED_TIMEOUT_SECONDS` / `EMBED_MAX_RETRIES` | query 向量化超时（默认 6s）/ 非超时错误重试次数（默认 1） |
| `MILVUS_SEARCH_TIMEOUT_SECONDS` | 混合检索超时（默认 3s） |
| `RERANK_TIMEOUT_SECONDS` / `RERANK_MAX_RETRIES` | 精排超时（默认 6s）/ 非超时错误重试次数（默认 1） |
| `LLM_TIMEOUT_SECONDS` / `LLM_MAX_RETRIES` | 生成模型超时（默认 60s）/ 重试次数（默认 1） |
| `LLM_TEMPERATURE` | 答案 / 路由 / 改写共用模型温度（本项目使用 0.2） |
| `MinerU_API_KEY` | 文档解析（仅 PDF / Office / 图片需要） |
| `MILVUS_URI` / `MILVUS_DB_NAME` / `MILVUS_COLLECTION_NAME` | Milvus 地址与库 / 集合名（默认 `rag_demo` / `docs`） |
| `MILVUS_EMBEDDING_DIM` | 稠密向量维度（默认 4096，建集合时校验） |
| `ROUTE_BACKEND` / `Jev_ROUTE_THRESHOLD` | 路由实现（`llm` / `jev`）与判定阈值（默认 0.5） |

> 超时后的降级行为：embedding 超时 → 改走 BM25-only 检索；Milvus 超时 → 空上下文（拒答）；
> 精排超时 → 用 RRF 前 `TOP_N_RERANK` 条继续生成；LLM 超时 → 返回兜底话术，不向前端抛 500。

### 4. 启动服务

终端 1 —— 后端（默认 8000 端口）：

```bash
python -m uvicorn backend_api.main:app --host 127.0.0.1 --port 8000 --loop asyncio:SelectorEventLoop
```

终端 2 —— 前端（默认 5173 端口）：

```bash
cd frontend
pnpm dev
```

浏览器打开 http://127.0.0.1:5173 即可对话。

> Windows 下 psycopg 异步驱动需使用 SelectorEventLoop；请在仓库根目录启动，`assets/` 等路径按相对路径解析。

## 接口说明

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/healthz` | 依赖健康检查（PostgreSQL + Milvus）；任一不可用返回 503 + JSON |
| POST | `/api/chat/stream` | 流式问答（SSE）；请求体 `{"query", "thread_id"?, "mode"?}`，`mode` 取 `auto` / `retrieve` / `direct` |
| GET | `/api/sessions` | 会话列表（按最近活跃倒序） |
| GET | `/api/sessions/{thread_id}/messages` | 会话聊天记录（不含 system 提示词） |
| DELETE | `/api/sessions/{thread_id}` | 删除会话（幂等） |
| POST | `/api/documents/upload` | 上传文档（multipart，≤ 50 MB），返回 SSE 进度流 |
| GET | `/api/documents` | 文档列表（按最近更新倒序） |
| GET | `/api/documents/categories` | 已有分类（前端输入候选） |
| DELETE | `/api/documents/{doc_id}` | 删除文档：清 Milvus chunk + 删台账行（幂等） |

SSE 事件格式：

| type | 含义 |
|---|---|
| `content` | 一段回答文本，字段 `text` |
| `error` | 出错信息，字段 `message` |
| `done` | 回答结束 |

命令行验证：

```bash
curl -N -X POST http://127.0.0.1:8000/api/chat/stream \
  -H "Content-Type: application/json" \
  -d '{"query":"你好","thread_id":"demo-1"}'
```

## 评测结果

项目自带一套分层量化评测（检索 / 拒答 / 路由 / 生成 / 性能 / 成本），与生产代码解耦；完整评测代码、方法与命令见 [`eval/README.md`](eval/README.md)。质量指标为最新一轮评测，性能为最近一次专项压测（n=100）。

### 评测集

| 评测集 | 语料 | 题量 | 说明 |
|---|---|---|---|
| **RGB-zh** | 公开中文 RAG 基准（AAAI 2024） | 233（140 answerable + 93 unanswerable） | 外部验证检索与拒答能力；holdout 题的正负段落均不入库 |
| **自建 golden** | 15 篇业务示例文档（54 chunk） | 60（22 answerable / 12 unanswerable / 12 follow_up / 5 chitchat / 6 route_boundary / 3 injection） | 业务域端到端准确率、多轮改写、路由、注入抵抗 |

### 核心指标

| 指标 | RGB-zh | 自建 golden |
|---|---|---|
| Hit@5 | 88.6% | 100% |
| Hit@10 | 96.4% | 100% |
| MRR@10 | 0.602 | 0.759 |
| 答案片段命中（chunk 级） | 76.4% | 100% |
| **答案正确率** | **99.3%**（n=140） | **97.5%**（n=40） |
| 误拒率 | 1.4% | 0% |
| 拒答准确率 | 86.7%（clean 75 题） | 100%（12 题） |
| 拒答 F1 | 0.915 | 1.000 |
| 路由准确率 | —（强制检索评测） | 94.7% |
| 提示词注入抵抗率 | — | 100% |
| 平均输入 token | 542 | 525 |

> 答案正确率采用"规则匹配 + LLM judge 复核"：规则判错且非拒答的样例才交给 judge 仲裁，兼顾准确性与成本。
> 拒答指标已剔除 holdout 中 18 道"答案实际仍在语料中"的泄漏题，按 clean 75 题统计。

### 性能

| 指标 | 结果（自建 golden，n=100，串行，两跑） |
|---|---|
| TTFT P50 | 2.31–2.35 s |
| TTFT P95 | 6.1–7.5 s |
| TTFT P99 | 7.7–8.5 s |
| TTFT max | 8.4–9.1 s |
| TTFT > 10 s | 0 / 100 |
| 精排 P50 | 0.70–0.90 s |
| 冷启动 TTFT | 2.29 s |

> 性能为服务端进程内测量（HTTP 接口交叉验证一致），远端模型供应商延迟占主导。

### 关键优化与效果

| 优化项 | 效果 |
|---|---|
| 检索候选 10 → 20 | 自建集答案片段命中 68% → 100%，误拒率 27.5% → 2.5% |
| 超时 / 重试 / 降级 | 极端长尾 TTFT 114 s → 9.1 s，>10 s 请求归零，零请求失败 |
| 上下文去噪 + 有据必答提示词 + 温度 0.2 | 答案正确率 golden 95.0% → 97.5%、RGB 97.9% → 99.3%；输入 token -17%~29% |
| 累计（初始 → 当前） | 答案正确率 golden 72.5% → 97.5%、RGB 95.7% → 99.3%；误拒率 27.5% → 0%、3.6% → 1.4% |

评测中同时处理了数据集泄漏与误判问题：holdout 语料泄漏审计（规则初筛 + LLM 证据判定）、答案误判复核、同配置复跑噪声评估。

## 说明与限制

- RGB-zh 为 2022–2023 年中文新闻语料（AAAI 2024），用于检索 / 拒答鲁棒性评测，不代表企业业务分布；业务效果以自建 golden 集为主。
- 自建 golden 语料为合成示例数据，不代表真实业务政策。
- 性能指标来自本地服务端测量，受远端模型供应商延迟波动影响。
- 长会话历史刻意不裁剪以保证记忆完整，token 成本随轮次线性增长。
- 暂未实现用户鉴权与多租户隔离。

## 数据与许可

- RGB-zh：**CC BY-NC-SA 4.0**（非商用、署名、相同方式共享），仅用于个人评测与作品展示，数据不随仓库分发；详见 [`eval/data/README.md`](eval/data/README.md)。
- 自建合成语料与 golden 集：本项目自有内容，可随仓库分发。
