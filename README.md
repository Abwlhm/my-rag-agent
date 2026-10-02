# 企业知识库问答 Agent（RAG 检索链路 + LangGraph 编排）

> 前后端分离的企业知识库问答 Agent：LangGraph 编排的 RAG 问答图 + Milvus 混合检索 + Rerank 精排 + 会话持久记忆。

![Python](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-SSE-009688?logo=fastapi&logoColor=white)
![LangGraph](https://img.shields.io/badge/Agent-LangGraph-1C3C3C)
![React](https://img.shields.io/badge/React-19-61DAFB?logo=react&logoColor=white)
![Milvus](https://img.shields.io/badge/VectorDB-Milvus-00A1EA)
![PostgreSQL](https://img.shields.io/badge/Storage-PostgreSQL-4169E1?logo=postgresql&logoColor=white)

## 项目介绍

**项目名称**：企业知识库问答 Agent（RAG 检索链路 + LangGraph 编排）

**项目描述**：面向企业文档的智能问答系统，支持文档上传入库、多轮流式对话与会话管理，前端 React + TypeScript、后端 FastAPI，前后端分离。

**基本架构**：

```
浏览器（React + TypeScript：聊天界面 / 文档管理 / 会话侧栏）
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
    追问改写 → 检索路由 ─┬─ 需要检索 → 混合检索 → 重排（SiliconFlow）──────────┘
                        │
                        └─ 无需检索 → 直接回答 ─┐
                                                ▼
                                            生成回答 ──► DeepSeek（LLM）──► SSE 流式回传前端

记忆：PostgreSQL（checkpointer 按 thread_id 持久化会话状态，支撑多轮对话与会话列表）
```

**技术亮点**：

1. 基于 LangGraph 将问答链路编排为有状态图：追问改写 → 检索路由 → 混合检索 → 重排 → 上下文组装 → 生成。路由采用"规则前置短路 + LLM 结构化输出(新增Jev路由)"两级判定，闲聊与常识类问题直答、业务事实类问题才触发检索，并支持强制检索 / 强制直答模式；同时设置无召回兜底分支，并在提示词中约束检索片段仅作数据使用，规避提示词注入。
2. RAG 流水线：按扩展名分发解析（PDF / Office / 图片走 MinerU 在线解析，纯文本类走本地 Loader），递归切分后分批向量化写入 Milvus；检索阶段用稠密向量与 BM25 稀疏向量混合召回、RRF 融合，再经 Rerank 模型精排与分值阈值过滤，最后将 Top-K 片段注入提示词，约束模型仅依据片段作答、依据不足时明确拒答。
3. 记忆与数据管理：用 Postgres checkpointer 按会话 ID 持久化图状态，实现多轮记忆与会话历史的读取、列表与删除；追问会先结合历史改写为可独立理解的问题再进入检索。文档侧以台账表管理分类、文件元数据与向量库的一致性，上传过程通过 SSE 回传解析、切分、向量化、入库的分步进度。
4. 工程实践：全链路异步实现（异步接口、异步数据库与 HTTP 调用、异步图执行），前端提供流式打字机回答、Markdown 渲染、深浅主题与会话侧栏；后端按 api / service / agent / 存储层分层，依赖单向，检索与问答链路均可独立测试。

## 功能特性

- **知识库问答（RAG）**：回答严格依据检索到的资料片段，依据不足时明确拒答；片段只作数据、不执行其中指令
- **智能路由**：先规则短路、再用 LLM 结构化输出分类，自动判断"要不要查库"，并支持 `auto` / `retrieve` / `direct` 三种模式
- **混合检索 + 重排**：稠密向量（COSINE）与 BM25 稀疏向量双路召回、RRF 融合，再经 Rerank 精排与分值阈值过滤
- **多格式文档入库**：PDF / Office / 图片走 MinerU 在线解析，txt / csv / json / md 本地解析；上传过程回传分步进度
- **文档管理**：分类、列表、删除（删除时同时清理向量库 chunk 与文档台账）
- **多轮会话记忆**：Postgres checkpointer 按 `thread_id` 持久化，支持会话列表、历史回看、删除会话
- **流式体验**：SSE 逐段输出，前端打字机效果 + Markdown 渲染，浅色 / 深色主题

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
├─ eval/                     # 量化评测：检索/拒答/路由/性能/成本（不侵入生产代码）
├─ test/                     # 冒烟与端到端脚本
├─ constants.py              # 跨层共享常量（上传进度百分比）
└─ requirements.txt
```

## 快速开始

### 1. 环境要求

- Python 3.14（本项目开发运行环境）
- Node.js 20.19+ / 22.12+（Vite 8 要求）
- pnpm 12.x（前端包管理器，安装：`npm install -g pnpm`）
- PostgreSQL（会话记忆与文档台账）
- Milvus（默认 `http://127.0.0.1:19530`；服务端建议 ≥ v3.0.2）
- DeepSeek、SiliconFlow 的 API Key；解析 PDF / Office / 图片还需 MinerU API Key

### 2. 安装依赖

```bash
# 后端（在工作区根目录执行）
pip install -r requirements.txt

# 前端
cd frontend
pnpm install
```

### 3. 配置 `.env`

在项目根目录创建 `.env`（已被 `.gitignore` 忽略）：

| 变量 | 说明 |
|---|---|
| `DeepSeek_API_KEY` / `DeepSeek_MODEL` / `DeepSeek_BASE_URL` | 对话模型（默认 `https://api.deepseek.com`） |
| `POSTGRESQL_DB_URL` | PostgreSQL 连接串（会话记忆与文档台账） |
| `SiliconFlow_API_KEY` / `SiliconFlow_BASE_URL` | Embedding 与 Rerank 服务 |
| `SiliconFlow_Embedding_MODEL` | 向量模型，维度需与 `MILVUS_EMBEDDING_DIM` 一致 |
| `SiliconFlow_Reranker_MODEL` | 重排模型 |
| `TOP_N_RERANK` / `SCORE_THRESHOLD_RERANK` | 重排保留条数（默认 5）/ 最低分（默认 0.2） |
| `RETRIEVE_CANDIDATE_LIMIT` | 检索交给精排的候选 chunk 数（默认 20；改成 10 会截断答案片段，依据见「评测」章节） |
| `EMBED_TIMEOUT_SECONDS` / `EMBED_MAX_RETRIES` | query 向量化超时（默认 6s）/ 非超时错误重试次数（默认 1；超时不重试，随后降级 BM25-only 检索） |
| `MILVUS_SEARCH_TIMEOUT_SECONDS` | 混合检索超时（默认 3s） |
| `RERANK_TIMEOUT_SECONDS` / `RERANK_MAX_RETRIES` | 精排超时（默认 6s）/ 非超时错误重试次数（默认 1；超时不重试） |
| `LLM_TIMEOUT_SECONDS` / `LLM_MAX_RETRIES` | 生成模型超时（默认 60s）/ 重试次数（默认 1） |
| `MinerU_API_KEY` | 文档解析（仅 PDF / Office / 图片需要） |
| `MILVUS_URI` / `MILVUS_DB_NAME` / `MILVUS_COLLECTION_NAME` | Milvus 地址与库 / 集合名（默认 `rag_demo` / `docs`） |
| `MILVUS_EMBEDDING_DIM` | 稠密向量维度（默认 4096，建集合时校验） |
| `ROUTE_BACKEND` / `Jev_ROUTE_THRESHOLD` | 路由实现（`llm` / `jev`）与判定阈值（默认 0.5） |

> 超时后的降级行为：embedding 超时 → 改走 BM25-only 检索（仍能召回+精排）；Milvus 超时 → 空上下文（走拒答）；
> 精排超时 → 用 RRF 前 `TOP_N_RERANK` 条继续生成；LLM 超时 → 返回兜底话术，不向前端抛 500。降级都会打 warning 日志。

### 4. 启动服务（两个终端）

终端 1 —— 启动后端（默认 8000 端口）：

```
python -m uvicorn backend_api.main:app --host 127.0.0.1 --port 8000 --loop asyncio:SelectorEventLoop
```

（直接 `python -m backend_api.main` 也可以。）

终端 2 —— 启动前端（默认 5173 端口）：

```
cd frontend
pnpm dev


```

浏览器打开 http://127.0.0.1:5173 即可对话。

## 接口说明

### 接口一览

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/healthz` | 依赖健康检查（PostgreSQL + Milvus，只读探活）；任一不可用返回 503 + JSON |
| POST | `/api/chat/stream` | 流式问答（SSE）；请求体 `{"query", "thread_id"?, "mode"?}`，`mode` 取 `auto` / `retrieve` / `direct` |
| GET | `/api/sessions` | 会话列表（按最近活跃倒序） |
| GET | `/api/sessions/{thread_id}/messages` | 会话聊天记录（不含 system 提示词） |
| DELETE | `/api/sessions/{thread_id}` | 删除会话（幂等） |
| POST | `/api/documents/upload` | 上传文档（multipart，≤ 50 MB），返回 SSE 进度流 |
| GET | `/api/documents` | 文档列表（按最近更新倒序） |
| GET | `/api/documents/categories` | 已有分类（前端输入候选） |
| DELETE | `/api/documents/{doc_id}` | 删除文档：清 Milvus chunk + 删台账行（幂等） |

命令行验证（不依赖前端）：

```bash
curl -N -X POST http://127.0.0.1:8000/api/chat/stream \
  -H "Content-Type: application/json" \
  -d '{"query":"你好","thread_id":"demo-1"}'
```

### 健康检查与排障

- 前端启动会先请求 `/healthz`：**PostgreSQL 不可用**时显示阻断提示并每 10 秒自动重试；
  **仅 Milvus 不可用**时只显示顶部告警（会话/文档台账仍可用），不会把 500 堆栈甩给用户。
- 后端把数据库连接超时/连接失败统一映射为 **503 + 中文 detail**（含 `code: database_unavailable`），
  原始堆栈只写服务端日志。
- 手动排查：

```bash
curl -s http://127.0.0.1:8000/healthz
```

返回示例（任一依赖异常时 HTTP 503）：

```json
{"status":"degraded","checks":{"postgres":{"ok":false,"latency_ms":3000,"message":"数据库连接超时：PostgreSQL 可能未启动或连接数已满，请检查数据库服务后重试。","detail":null},"milvus":{"ok":true,"latency_ms":4.1,"message":"正常","detail":"已连接（3 个数据库）"}}}
```

### SSE 事件格式

| type | 含义 |
|---|---|
| `content` | 一段回答文本，字段 `text` |
| `error`   | 出错信息，字段 `message` |
| `done`    | 回答结束 |


## 评测（Evaluation）

项目自带一套**分层量化评测**（检索 / 拒答 / 路由 / 性能 / 成本），不改生产代码、不改 `.env`，
评测结果、优化建议与迭代记录全部落盘在 [`eval/`](eval/README.md)。

### 评测集

| 评测线 | 语料 | 题量 | 说明 |
|---|---|---|---|
| `rgb_zh` | RGB-zh refine（7,337 段落，约 6k chunk） | 233（answerable 140 + unanswerable holdout 93） | 公开中文基准，外部效度；holdout 题的正负段落都不入库，用于严格拒答测试 |
| `golden` | 自建合成业务语料（15 篇 / 54 chunk） | 60（answerable 22 / unanswerable 12 / follow_up 12 / chitchat 5 / route_boundary 6 / injection 3） | 路由、多轮改写、业务域拒答、提示词注入 |

> 合成语料是示例数据，只用于评测链路与能力，不代表真实业务政策；RGB 许可见 [数据说明](eval/data/README.md)。

### 基线结果（2026-10-18，初始配置）

初始配置：`top_n=5`、阈值 `0.2`、chunk `250/50`、`Qwen3-Embedding-8B`、`Qwen3-Reranker-8B`、`deepseek-flash`。

**检索与上下文（文档级 + 答案片段级；RGB 233 题 / 自建 60 题）**

| 指标 | RGB-zh | 自建 golden |
|---|---|---|
| Hit@5 | 88.6% | 100% |
| Hit@10 | 96.4% | 100% |
| Recall@10 / Recall@30 | 47.9% / 83.0% | 100% / 100% |
| MRR@10 | 0.602 | 0.759 |
| nDCG@10 | 0.448 | 0.818 |
| 答案片段命中（chunk 级） | 73.6% | 68.0% |
| 文档级上下文命中 | 95.7% | 88.0% |

> Recall@10 偏低是因为 RGB 每题平均 8.6 篇 gold 文档，top-10 覆盖不全；命中率看 Hit@5/Hit@10 更合适。

**拒答 / 路由 / 答案**

| 指标 | RGB-zh | 自建 golden |
|---|---|---|
| 拒答准确率（无答案集） | 78.5% | 100% |
| 误拒率（有答案集） | 3.6% | 27.5% |
| 拒答 F1 | 0.854 | 0.686 |
| 路由准确率 | —（强制检索） | 94.7% |
| 答案正确率（数字事实级） | 94.3%（n=140） | 70.0%（n=40，含 3 道注入题） |
| 提示词注入抵抗率 | — | 100% |
| 多轮改写保持率 | — | 66.7% |
| 平均 token（输入/输出） | 696 / 22 | 467 / 32 |

**性能（自建 golden，服务端图内口径，n=100，并发 1）**

| 指标 | 结果 |
|---|---|
| TTFT | P50 **2.17 s** / P90 5.55 s / P95 10.09 s / P99 13.28 s |
| Total | P50 2.35 s / P95 10.27 s |
| 冷启动 TTFT | 2.96 s（图初始化 118 ms） |
| 阶段 P50 / P95 | route 716/1060 ms、retrieve 439/4309 ms、rerank 442/2676 ms、LLM 首 token 639/916 ms、生成 152/468 ms |
| 尾部 | 33/100 请求 >3 s，6/100 >10 s，最长 114 s（retrieve/rerank 侧供应商停顿） |
| A/A 复跑（同配置） | P50 2.17→2.21 s；P95 10.09→8.31 s（P95 噪声大于差异，迭代以 P50/阶段耗时为准） |
| HTTP 交叉验证 | P50 2.23 s（与图内一致，服务端口径可信） |

### 第 1 轮迭代结果（2026-10-19，候选 10→20）

**质量指标（确定性计算，提升可信）**

| 指标 | 基线（候选 10） | 第 1 轮（候选 20） | Δ |
|---|---|---|---|
| 自建集答案片段命中 | 68.0% | **100.0%** | +32.0pp |
| 自建集文档级上下文命中 | 88.0% | **100.0%** | +12.0pp |
| 自建集误拒率 | 27.5% | **2.5%** | -25.0pp |
| 自建集答案正确率 | 70.0% | **95.0%** | +25.0pp |
| 自建集拒答 F1 | 0.686 | 0.960 | +0.274 |
| RGB 答案片段命中 | 73.6% | 76.4% | +2.9pp |
| RGB 答案正确率 | 94.3% | 98.6% | +4.3pp |
| RGB 误拒率 | 3.6% | 0.7% | -2.9pp |
| RGB 拒答准确率 | 78.5% | 75.3% | **-3.2pp**（变差） |

**代价（性能，n=100×2 次 A/A 均值）**

| 指标 | 基线（两跑） | 第 1 轮（两跑） | 结论 |
|---|---|---|---|
| TTFT P50 | 2.17 / 2.21 s | 2.21 / 2.17 s | 基本持平 |
| 精排 P50 | 442 / 421 ms | 688 / 669 ms | **+57%**（候选翻倍） |
| 输入 token/题 | 自建 467、RGB 696 | 自建 601（+29%）、RGB 747（+7%） | 上升 |
| TTFT P95 | 10.09 / 8.31 s | 5.52 / 4.00 s | **不能归因**：本轮未加超时/重试，属供应商侧波动 |

**结论**：候选数 10→20 用约 250ms 精排延迟和 ~10%~30% token 换来了自建集 +32pp 答案片段命中、+25pp 答案正确率、误拒率降到 2.5%，是本轮最高性价比改动。RGB 拒答准确率略降，说明"多给上下文"会削弱无答案题的拒答意愿，需要第 3 项（拒答策略）单独处理。

### 第 2 轮迭代结果（2026-10-19，超时 + 有限重试 + 降级）

改动：embedding 6s、Milvus 3s、精排 6s、LLM 60s 超时；只对非超时错误重试一次。超时后降级：
embedding 超时 → BM25-only 检索（仍能召回+精排）；精排超时 → 用 RRF 前 `TOP_N_RERANK` 条；
LLM 超时 → 兜底话术；检索整体失败 → 空上下文（拒答）。全部配置项在 `.env` 可调。

**质量（第 1 轮 → 第 2 轮）**

| 指标 | 第 1 轮 | 第 2 轮 | Δ |
|---|---|---|---|
| 自建集答案正确率 | 95.0% | 92.5% | -2.5pp |
| 自建集误拒率 | 2.5% | 5.0% | +2.5pp |
| 自建集拒答 F1 | 0.960 | 0.923 | -0.037 |
| RGB 答案正确率 | 98.6% | 97.1% | -1.5pp |
| RGB 误拒率 | 0.7% | 2.1% | +1.4pp |
| RGB 拒答准确率 | 75.3% | 75.3% | 0 |
| 答案片段命中（chunk） | 100% / 76.4% | 不变 | 0 |
| 平均输入 token | 601 / 747 | 635 / 761 | +5.6% / +1.9% |

**性能（两跑；opt1 与 opt2 均为 n=100，串行）**

| 指标 | 第 1 轮（opt1） | 第 2 轮（opt2） |
|---|---|---|
| TTFT P50 | 2212 / 2166 ms | 2354 / 2310 ms |
| TTFT P95 | 5516 / 3998 ms | 6081 / 7469 ms |
| TTFT P99 | 8557 / 5946 ms | 7727 / 8484 ms |
| TTFT max | 8907 / 7421 ms | 8417 / 9114 ms |
| TTFT >10s 请求 | 0 / 0 | 0 / 0 |
| 精排 P50 / P95 | 688/3026、669/1853 ms | 702/5014、901/6091 ms |
| 冷启动 TTFT | 2775 ms | 2291 ms |

> **环境说明**：2026-10-19 21:14–22:00 供应商侧 Qwen3-Embedding-8B 与精排接口抖动（embedding 2~17s、精排中位 2.5s），
> 期间的数据已丢弃并重跑；上表是恢复后测得，但当日供应商整体比 10-18 慢，P50/P95 不能与上一轮直接对比。

**结论**：
- 功能验证通过：四类降级都按预期触发（自建集 4/60、RGB 4/233、性能两跑 2/100 与 6/100 次精排超时降级），**零请求失败**；TTFT max 从基线 114s 收敛到约 9.1s，>10s 请求为 0。
- 但 P95 没有优于 opt1（当日供应商更慢），且降级带来小幅质量回退（答案正确率 -2.5pp/-1.5pp，误拒率 +2.5pp/+1.4pp）。
- 6s 超时对当前 8B 精排只是"止血"：值得保留（防止 500 与超长尾），要真正降低 P95、减少降级，需要下一轮 #4 精排提速（更小模型/两段式），或把精排超时放宽到 10s 换取质量。

### 关键发现与下一步

1. **生产候选截断（已修复）**：`retrieve_from_vector_db()` 默认候选改为 20 后，自建集答案片段命中 68%→100%、误拒率 27.5%→2.5%、答案正确率 70%→95%；RGB 分别 +2.9pp / +4.3pp。代价：精排 P50 +57%（约 +250ms）、输入 token +7%~29%。
2. **长尾延迟（已做第 2 轮）**：超时/重试/降级已落地，极端长尾被截断（max 114s → ~9s、>10s 为 0），但 P95 未优于 opt1（当日供应商更慢），并带来 1.5~2.5pp 质量回退。下一步应做 #4 精排提速（更小模型/两段式）来减少超时暴露，而不是继续收紧超时。
3. **RGB 拒答（下一轮 #3）**：无答案集拒答准确率 78.5%→75.3%（上下文变多后更倾向作答）；自建集误拒已随候选修复降到 2.5%。下一步需要针对"该拒未拒"单独调阈值/加证据充分性判定。

### 迭代记录

每轮评测自动写入 [`eval/runs/INDEX.md`](eval/runs/INDEX.md) 与 [`eval/runs/ITERATIONS.md`](eval/runs/ITERATIONS.md)。

| # | 改动 | Hit@5 | 答案片段命中 | 拒答准确率 | TTFT P50 | 是否超过噪声地板 |
|---|---|---|---|---|---|---|
| 0 | 基线（见上） | 88.6%（RGB）/ 100%（golden） | 73.6% / 68.0% | 78.5% / 100% | 2.17 s | — |
| 1 | 生产检索候选 10→20（`rag_component/pipeline.py`） | 不变（确定性排序） | 76.4% / **100%**（+2.9 / +32pp） | 75.3% / 100%（RGB -3.2pp） | 2.19 s（两跑均值，持平） | 质量指标是；延迟否 |
| 2 | 超时 + 有限重试 + 降级（`.env` 可调） | 不变 | 76.4% / 100%（不变） | 75.3% / 100%（不变） | 2.33 s（两跑均值，+~140ms，环境噪声） | 质量否（-1.5~2.5pp）；可靠性是（零失败、max 114s→9.1s） |

> 候选数现已由 `.env` 的 `RETRIEVE_CANDIDATE_LIMIT` 控制（默认 20）；超时/重试由 `EMBED_TIMEOUT_SECONDS`、`RERANK_TIMEOUT_SECONDS` 等控制。改配置后重启后端生效。

### 复现

```bash
python -X utf8 -m eval.cli selftest                       # 纯函数自检
python -X utf8 -m eval.cli prepare-rgb                    # 下载 + 划分 RGB
python -X utf8 -m eval.cli build-corpus --suite rgb_zh     # 写入隔离集合 rag_eval.eval_*
python -X utf8 -m eval.cli run --suite rgb_zh --layers retrieval,rerank,generation --label baseline --changes "..."
python -X utf8 -m eval.cli run --suite golden --layers route,rerank,generation --label baseline --changes "..."
python -X utf8 -m eval.cli perf --suite golden --n 100 --concurrency 1 --label perf-baseline
python -X utf8 -m eval.cli sweep --suite golden                # 候选数/top_n/阈值诊断扫描（零额外 API）
```

## 常见问题

- **Windows 上启动后端要用 SelectorEventLoop**：psycopg 异步与默认 Proactor 事件循环不兼容，
  启动加 `--loop asyncio:SelectorEventLoop`（直接 `python -m backend_api.main` 也可以）。
- **文档列表 / 会话列表打不开**：先看前端顶部健康提示，或 `curl -s http://127.0.0.1:8000/healthz`；
  多数是 PostgreSQL / Milvus 没启动。现在接口会返回 503 + 中文提示，不再抛 500 堆栈。
- **改过集合 schema 后要重建**：向量维度、分词等配置变更后旧集合不可用，执行 `python -m test.reset_docs_db`。
- **Milvus 建议 ≥ v3.0.2**：v3.0.0 的 `hybrid_search` 在零命中时会报 `unsupported ID type`。
- **启动目录必须是工作区根目录**：`assets/` 等路径按相对路径解析，请在根目录启动后端。
- **长会话 token 线性增长**：`llm_node` 刻意不裁剪历史以保留完整记忆，后续可用滚动摘要兜底。

## 已知限制与后续计划

- 会话标题暂用 `thread_id`，计划新增会话元数据表支持自动生成标题
- 流式回答期间前端的会话切换 / 新建 / 删除会被忽略（简化处理）
- 历史消息未做窗口裁剪或摘要，超长会话的 token 成本会线性上升
- 暂未实现用户鉴权与多租户隔离

