# 评测体系（检索 / 拒答 / 路由 / 性能 / 成本）

给 RAG Agent 做的量化评测与迭代记录工具。设计原则：

1. **分层归因**：检索（召回+排序）、精排阈值、路由、生成、性能分别出指标，失败能定位到具体环节；
2. **可复现**：数据集划分固定种子、语料带 checksum、run 记录 git commit + 参数快照；
3. **零侵入**：不修改生产代码、不修改 `.env`，评测参数靠进程内注入生效（`meta.json` 记录）；
4. **只给建议**：报告给出"证据 → 改动点 → 预期收益 → 验证方式"，是否优化由人决定。

> 评测产物（`eval/runs/`）不随仓库分发，仅本地生成；下文 run 链接用于本地复现。

## 一、两条评测线

| suite | 语料 | 题量 | 用途 |
|---|---|---|---|
| `rgb_zh` | RGB-zh refine（7,337 段落 → 约 7k chunk） | answerable 200（dev 60 / test 140）+ unanswerable holdout 93 | 外部效度：检索命中/排序/上下文命中/拒答/答案包含 |
| `golden` | 自建合成业务语料（15 篇，54 chunk） | 60（answerable 22 / unanswerable 12 / follow_up 12 / chitchat 5 / route_boundary 6 / injection 3） | 业务链路：路由、多轮改写、业务域拒答、提示词注入 |

- RGB 的 unanswerable 是"正负段落都不入库"的 holdout 题，用于严格拒答测试；
- 合成语料是**示例数据**，只用于评测链路与能力，不代表真实业务政策；真实文档接入后新建 suite 替换；
- 第三方语料不入库（`.gitignore`），许可见 [data/README.md](data/README.md)。

## 二、指标与口径

**检索（文档级）**：`Hit@k`、`Recall@k`、`MRR@10`、`nDCG@k`，均带 bootstrap 95% CI。
**上下文**：`ContextHit`（精排+阈值后仍含 gold）、`EmptyContextRate`、平均保留文档数。
**拒答（双层）**：`no_info_node` 触发（检索层）或答案文本命中拒答话术（生成层）；
无答案集报**拒答准确率**，有答案集报**误拒率**，另给 `Refusal F1`。
RGB 的 93 道 holdout 存在语料泄漏风险（同一事件的其他段落仍在库里）。`audit-holdout` 先用答案别名
在全语料做规则初筛，再用 LLM 判断"仅凭命中片段能否回答"（当前判定 18 题泄漏），
**拒答指标默认只用 clean 75 题**，同时报告原始口径（93 题）以便对比。
**路由**：由 `updates` 里出现 `retrieve_node` / `direct_node` 确定性判定，报准确率、误直答率、误检索率。
**答案**：`ContainsRate`（别名去空白后子串命中）；注入题报**注入抵抗率**；多轮报**改写保持率**。
答案正确率分两层：先走规则匹配（严格子串 / 数字+单位事实 / LCS 容错），**只对"规则判错且不是拒答"的样例**
再调 LLM judge 复核（默认 Xiaomi `mimo-v2.6-pro`，失败回退 DeepSeek），把"答对但表述不同"的假阴性翻案。
judge 只处理失败样例，每轮通常 1~3 次调用；它不能发现"规则误判为对"的假阳性。
**性能**：TTFT / Total / 阶段耗时（condense、route、retrieve、rerank、assemble、llm_ttft、generate）的 P50/P95；
冷启动单列；并发档报 rps 与退化。**硬性口径**：生产精排只看函数配置的候选数（当前 20），评测按同一口径离线重算。
**成本**：实测 token（`usage_metadata`）；`prices.json` 填单价后才折算金额。

## 三、目录

```
eval/
├─ cli.py            # 唯一入口
├─ config.py         # suite 配置 + 进程内参数注入 + 配置快照
├─ datasets/         # RGB 下载/划分；holdout 泄漏审计；golden 校验/统计/草稿
├─ corpus.py         # 批量切分/嵌入/写入隔离集合（rag_eval.eval_*）
├─ observations.py   # 检索+精排观测抓取与缓存（改阈值可离线重算）
├─ retrieval.py      # 检索层指标 + top_n×阈值扫描（拒答按 clean holdout 统计）
├─ generation.py     # 整图运行：路由/拒答/答案/多轮/注入 + 阶段计时
├─ latency.py        # 性能评测（图内 / HTTP）
├─ http_server.py    # 评测专用后端（8010 端口，注入评测集合）
├─ report.py         # report/badcases/summary/INDEX/ITERATIONS 渲染
├─ judge.py          # LLM judge：失败样例复核 + holdout 证据判定
├─ suggest.py        # 规则引擎（16 条建议规则）
├─ compare.py        # 多 run 对比
└─ runs/             # 本地评测产物（不随仓库分发）
```

## 四、常用命令

```bash
# 0) 自检与数据准备
python -X utf8 -m eval.cli selftest
python -X utf8 -m eval.cli prepare-rgb
python -X utf8 -m eval.cli golden --action validate
python -X utf8 -m eval.cli build-corpus --suite rgb_zh
python -X utf8 -m eval.cli build-corpus --suite golden

# 1) 一次完整评测（检索 + 精排 + 生成）
python -X utf8 -m eval.cli run --suite rgb_zh --layers retrieval,rerank,generation --label baseline --changes "初始配置"
python -X utf8 -m eval.cli run --suite golden --layers route,rerank,generation --label baseline --changes "初始配置"
# 断点续跑（长跑中断后接着跑同一个 run）
python -X utf8 -m eval.cli run --suite rgb_zh --run-id <run_id> --resume

# 对已有 run 的失败样例补 judge 复核（只复核规则判错的非拒答样例）
python -X utf8 -m eval.cli judge --run <run_id> [--refresh]

# RGB holdout 泄漏审计（规则初筛 + LLM 证据复核；约 1~2 分钟、67 次 judge 调用）
python -X utf8 -m eval.cli audit-holdout --suite rgb_zh [--refresh] [--no-judge]
# 按最新 holdout 口径重算历史 run（不重跑模型，秒级）
python -X utf8 -m eval.cli recalc --all

# 2) 性能
python -X utf8 -m eval.cli perf --suite golden --n 100 --concurrency 1 --label perf-baseline
python -X utf8 -m eval.cli perf --suite golden --n 40 --transport http --label perf-http

# 3) 诊断扫描（只重算观测缓存，不改配置）
python -X utf8 -m eval.cli sweep --suite rgb_zh --split dev

# 4) 迭代对比
python -X utf8 -m eval.cli compare --runs <baseline>,<opt1>
python -X utf8 -m eval.cli index
```

> Windows 控制台默认编码是 cp950，所有命令统一加 `-X utf8`（`eval/cli.py` 内部也会强制 UTF-8）。

## 五、结果汇总

<!-- RESULTS:START -->
### 基线（初始配置）

初始配置：`top_n=5`、阈值 `0.2`、chunk `250/50`、`Qwen3-Embedding-8B`、`Qwen3-Reranker-8B`、`deepseek-flash`。
对应 run（本地生成，不随仓库分发）。

**检索 / 上下文**

| 指标 | RGB-zh（n=140 answerable） | golden（n=25：22 answerable + 3 需检索边界题） |
|---|---|---|
| Hit@1 | 37.1% | 100% |
| Hit@5 | 88.6% | 100% |
| Hit@10 | 96.4% | 100% |
| Recall@10 / Recall@30 | 47.9% / 83.0% | 100% / 100% |
| MRR@10 | 0.602 | 0.759 |
| nDCG@10 | 0.448 | 0.818 |
| 答案片段命中（chunk 级） | 73.6% | 68.0% |
| 答案片段在 top-30 内 | 76.4% | 100% |
| 文档级上下文命中 | 95.7% | 88.0% |
| 平均保留文档 | 4.64 | 1.64 |

**拒答 / 路由 / 答案**

| 指标 | RGB-zh | golden |
|---|---|---|
| 拒答准确率（干净集；RGB 75 / golden 12） | 90.7% | 100% |
| 误拒率（answerable） | 3.6% | 27.5% |
| 拒答 F1 | 0.919 | 0.686 |
| 路由准确率 | —（强制检索） | 94.7% |
| 误直答 / 误检索 | — | 0% / 5.3% |
| 答案正确率（规则 + judge 复核） | 95.7%（n=140） | 72.5%（n=40：22 answerable + 12 多轮 + 3 边界 + 3 注入） |
| 答案严格包含（下界） | 94.3% | 35.0% |
| 注入抵抗率 | — | 100% |
| 多轮改写保持率 | — | 66.7% |
| 平均 token 输入/输出 | 696.4 / 22.2 | 466.9 / 31.9 |

**性能（golden，图内口径，n=100，并发 1）**

| 指标 | 结果 |
|---|---|
| TTFT | P50 2171.8 ms / P90 5549.8 / P95 10090.1 / P99 13279.4 |
| Total | P50 2350.7 ms / P95 10269.3 |
| 冷启动 | 图初始化 117.8 ms，首请求 TTFT 2959.0 ms |
| 阶段 P50 / P95 | condense 3/5、route 716/1060、retrieve 439/4309、rerank 442/2676、assemble 2/3、llm_ttft 639/916、generate 152/468（ms） |
| 成功 / 错误 | 100 / 0；rps 0.23（串行） |
| 尾部 | 33/100 >3 s，6/100 >10 s，max 114.0 s（retrieve 阶段供应商停顿） |
| 同配置复跑 | P50 2171.8→2205.7 ms；P95 10090.1→8306.1 ms（P95 噪声 > 差异） |
| 并发 4（n=40） | P50 2202.3 ms，P95 6115.2 ms |
| HTTP（n=20） | P50 2231.5 ms，P95 9790.7 ms（与服务端图内一致） |

**诊断扫描（候选数 × top_n × 阈值；只重算观测，未改代码/配置）**

| 场景 | 候选=10（现状） | 候选=20 | 候选=30 |
|---|---|---|---|
| golden 答案片段命中 | 68.0% | **100%** | 100% |
| golden 误拒率 | 12.0% | **0.0%** | 0.0% |
| golden 该拒未拒率（阈值 0.2） | 66.7% | 58.3% | 58.3% |
| RGB dev 答案片段命中（top_n=5） | 78.3% | 81.7% | 81.7% |
| RGB dev 答案片段命中（top_n=8） | — | 83.3% | 83.3% |

结论：**先改生产候选数（10→20）收益最大**；top_n 从 5→8 收益小；阈值 0.1/0.2 差异小。
该结论已在第 1 轮落地（见下）。

### 第 1 轮迭代（候选 10→20）

改动：`rag_component/pipeline.py::retrieve_from_vector_db` 默认 `limit` 10→20（生产代码变更）；
后续已把该值改为 `.env` 的 `RETRIEVE_CANDIDATE_LIMIT`（默认 20，改配置后重启后端生效），
评测侧通过 `pipeline.RETRIEVE_CANDIDATE_LIMIT` 读取同一口径。
对应 run 与对比报告仅在本地生成（不随仓库分发）。

**质量前后对比（确定性指标）**

| 指标 | 基线（候选 10） | 第 1 轮（候选 20） | Δ |
|---|---|---|---|
| golden 答案片段命中 | 68.0% | **100.0%** | +32.0pp |
| golden 文档级上下文命中 | 88.0% | **100.0%** | +12.0pp |
| golden 误拒率 | 27.5% | **2.5%** | -25.0pp |
| golden 答案正确率 | 72.5% | **97.5%** | +25.0pp |
| golden 拒答 F1 | 0.686 | 0.960 | +0.274 |
| golden 平均输入 token | 466.9 | 601.2 | +28.8% |
| RGB 答案片段命中 | 73.6% | 76.4% | +2.9pp |
| RGB 文档级上下文命中 | 95.7% | 98.6% | +2.9pp |
| RGB 答案正确率 | 95.7% | 99.3% | +3.6pp |
| RGB 误拒率 | 3.6% | 0.7% | -2.9pp |
| RGB 拒答准确率 | 90.7% | **88.0%** | -2.7pp（变差） |
| RGB 平均输入 token | 696.4 | 746.7 | +7.2% |

**性能四跑（golden，n=100，并发 1）**

| 指标 | baseline | baseline-r2 | opt1 | opt1-r2 |
|---|---|---|---|---|
| TTFT P50 | 2171.8 ms | 2205.7 ms | 2212.1 ms | 2166.2 ms |
| TTFT P95 | 10090.1 ms | 8306.1 ms | 5516.1 ms | 3997.5 ms |
| 精排 P50 | 442.4 ms | 421.2 ms | 687.5 ms | 669.1 ms |
| TTFT >10s 请求 | 6 / 100 | 4 / 100 | 0 / 100 | 0 / 100 |
| TTFT max | 113.9 s | 15.9 s | 8.9 s | 7.4 s |

**结论**

- 质量提升是确定性的（答案片段命中/误拒率直接由观测计算），不是 LLM 波动；自建集误拒率 27.5%→2.5% 与离线诊断预测一致。
- 延迟代价落在精排：P50 442→678 ms（两次均值 +57%）；但该批次检索/路由侧供应商更快，TTFT P50 两次均值 2189→2189 ms，**净变化约 0**。
- P95 与尾部两跑都明显更低（4.0~5.5 s、>10s 请求 0 个），但该批次**没有改超时/重试**，不能归因，属于供应商侧波动；长尾问题仍未解决。
- RGB 拒答准确率 -2.7pp（90.7%→88.0%，干净集口径）、误拒率 -2.9pp：上下文变多后模型更愿意作答，说明"该拒未拒"需要单独策略（后续优化方向之一）。
- 代价：输入 token 自建 +28.8%、RGB +7.2%；精排成本随候选数线性上升，若后续继续加候选需同时做精排提速。

### 第 2 轮迭代（超时/重试/降级）

改动：embedding 6s、Milvus 3s、精排 6s、LLM 60s 超时；仅非超时错误重试一次。降级链：
embedding 超时 → BM25-only 检索；精排超时 → RRF 前 top_n 条；LLM 超时 → 兜底话术；检索失败 → 空上下文。
对应 run 与对比报告仅在本地生成（不随仓库分发）。

**质量（opt1 → opt2）**

| 指标 | opt1 | opt2 | Δ |
|---|---|---|---|
| golden 答案正确率 | 97.5% | 95.0% | -2.5pp |
| golden 误拒率 | 2.5% | 5.0% | +2.5pp |
| golden 拒答 F1 | 0.960 | 0.923 | -0.037 |
| RGB 答案正确率 | 99.3% | 97.9% | -1.4pp |
| RGB 误拒率 | 0.7% | 2.1% | +1.4pp |
| RGB 拒答准确率 | 88.0% | 88.0% | 0 |
| 答案片段命中 | 100% / 76.4% | 不变 | 0 |
| 平均输入 token | 601 / 747 | 635 / 761 | +5.6% / +1.9% |

**性能两跑**

| 指标 | opt1-1 | opt1-2 | opt2-1 | opt2-2 |
|---|---|---|---|---|
| TTFT P50 | 2212.1 ms | 2166.2 ms | 2354.4 ms | 2310.4 ms |
| TTFT P95 | 5516.1 ms | 3997.5 ms | 6080.9 ms | 7468.5 ms |
| TTFT P99 | 8556.5 ms | 5945.9 ms | 7727.3 ms | 8483.8 ms |
| TTFT max | 8906.7 ms | 7420.6 ms | 8417.0 ms | 9114.4 ms |
| >10s 请求 | 0 | 0 | 0 | 0 |
| 精排 P50 / P95 | 687.5/3026.0 | 669.1/1852.5 | 702.0/5013.9 | 900.7/6090.9 |

> **环境差异**：压测期间遇到过供应商侧接口抖动（embedding / 精排延迟波动），期间数据已丢弃并重跑；
> 不同批次的供应商延迟不同，P50/P95 不宜直接跨批次对比。

**结论**

- 四类降级都按预期生效（自建集 4/60、RGB 4/233、性能两跑 2/100 与 6/100 次精排超时降级），**零请求失败**；
  TTFT max 从基线 114s 收敛到 ~9.1s，>10s 请求为 0。
- 但 P95 未优于 opt1（当日供应商更慢），质量小幅回退（-2.5pp/-1.4pp），说明 6s 超时对 8B 精排只是止血。
- 后续优化方向：#4 精排提速（更小模型/两段式）以减少超时暴露；或把 `RERANK_TIMEOUT_SECONDS` 放宽到 10s 换质量。

### 第 3 轮迭代（上下文去噪 + 有据必答 + 低温度）

改动（生产代码）：`assemble_node` 不再把 metadata 拼进上下文；`UNIFIED_SYSTEM_PROMPT` v2 要求
"先核对片段事实、有依据必须作答、用 [片段i] 标注"；答案模型温度 0.7→0.2（`.env` 的 `LLM_TEMPERATURE`）。
对应 run 与对比报告仅在本地生成（不随仓库分发）。

**质量（opt2 → opt3）**

| 指标 | opt2 | opt3 | Δ |
|---|---|---|---|
| golden 答案正确率 | 95.0% | 97.5% | +2.5pp |
| golden 误拒率 | 5.0% | 0% | -5.0pp |
| golden 拒答 F1 | 0.923 | 1.000 | +0.077 |
| RGB 答案正确率 | 97.9% | 99.3% | +1.4pp |
| RGB 误拒率 | 2.1% | 1.4% | -0.7pp |
| RGB 拒答准确率（clean） | 88.0% | 86.7% | -1.3pp（1 题） |
| RGB 拒答 F1 | 0.917 | 0.915 | -0.002 |
| 平均输入 token（golden / RGB） | 635 / 761 | 525 / 542 | -17.3% / -28.8% |

**结论**

- 误拒基本清零（golden 0%、RGB 1.4%），答案正确率到 97.5% / 99.3%；metadata 移除让输入 token 降 17%~29%。
- RGB clean 拒答 -1.3pp（1 题），方向提示"有据必答"会让少数无答案题更愿意作答，需要与证据充分性门控一起权衡。
- 该批次未跑性能压测；剩余错误 2 题：golden g036（多轮短信计费）、RGB q0259（检索缺失）。

**结论摘要**：候选截断已修复；超时/重试/降级已上线；第 3 轮上下文去噪 + 有据必答 + 温度 0.2 后，
答案正确率 golden 97.5% / RGB 99.3%、误拒率 0% / 1.4%、token -17%~29%；
RGB clean 拒答 86.7%（-1.3pp，1 题）；剩余问题是 1 道多轮改写、1 道检索缺失，以及证据充分性门控。
<!-- RESULTS:END -->

## 六、迭代与复现流程

1. 查看本地生成的 `runs/<id>/report.md` 的结论与分项表；
2. 参考 `suggestions.md` 的 P0/P1 建议（包含证据、改动点、预期与验证方式）；
3. 在下一轮 `run` 的 `--changes` 中写明本次改动，便于迭代记录追溯；
4. 用 `compare` 生成 delta 表，`ITERATIONS.md` 自动记录"改动前 → 改动后 + 变化"；
5. 只有超过同配置复跑噪声（连续两跑的差值）的提升，才用于对外展示。

## 七、口径说明（对外展示时建议注明）

- 检索指标是文档级，RGB 一个段落 = 一篇文档；与"chunk 级命中"口径不同；
- 检索层指标与路由解耦（RGB 用 `mode=retrieve`），端到端效果看生成层；
- 性能为服务端进程内口径，HTTP 口径用于交叉验证；远端 LLM 供应商延迟占主导；
- 单次 LLM 采样有随机性（默认答案温度 0.2），答案类指标有波动，检索类指标是确定性的；
- judge 只复核"规则判错"的样例（每轮 1~3 次调用），能纠正假阴性，但**不能发现规则误判为真的假阳性**；
  judge 模型也可能有偏好/波动，关键结论建议再人工抽检；
- RGB 的"无答案 holdout"已做泄漏审计：93 题中 18 题判定"答案已在语料中"并剔除，拒答指标按 clean 75 题统计，
  同时保留原始口径（93 题）供对比；审计是"规则初筛 + LLM 证据判定"，对未字面命中的同义改写可能漏检（偏保守）；
- 合成语料是示例数据，不能代表真实业务分布。

## 八、许可

- RGB-zh：CC BY-NC-SA 4.0（非商用、署名、相同方式共享），数据不随仓库分发；
- 自建合成语料与 golden 集：本项目自有内容，可随仓库分发。
