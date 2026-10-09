# 评测数据

本目录只放**评测脚本可复现的数据描述与自建数据**；第三方语料与派生文件不入库。

## 目录约定

| 路径 | 内容 | 是否入库 |
|---|---|---|
| `eval/data/synthetic/docs/*.md` | 自建合成业务语料（15 篇，UTF-8） | ✅ |
| `eval/data/synthetic/golden_v1.jsonl` | 自建 golden 评测集（60 题） | ✅ |
| `eval/data/raw/rgb/zh_refine.json` | RGB-zh 原始数据（下载得到，3.9 MB） | ❌ gitignore |
| `eval/data/prepared/rgb/{queries,corpus}.jsonl`、`manifest.json` | RGB 派生评测集（脚本生成） | ❌ gitignore |
| `eval/data/prepared/rgb/holdout_audit.json` | holdout 泄漏审计明细（逐题判定 + 证据片段） | ❌ gitignore |
| `eval/data/prepared/<suite>/corpus_stats.json` | 语料入库统计（集合名/chunks/checksum） | ❌ gitignore |

## 公开基准：RGB-zh

- 来源：[chen700564/RGB](https://github.com/chen700564/RGB) 的 `data/zh_refine.json`
- 许可：**CC BY-NC-SA 4.0（非商业、需署名、相同方式共享）**，仅用于本项目个人评测/作品集展示，不二次分发
- 规模（实测）：300 条查询；去重后 7,337 个段落，段均 190 字
- 字段：`id/query/answer(list)/positive(list)/negative(list)`

复现：

```bash
python -X utf8 -m eval.cli prepare-rgb --force
python -X utf8 -m eval.cli build-corpus --suite rgb_zh --force
```

划分口径（固定 `seed=42`）：

- `answerable` 200 题（dev 60 / test 140），其正/负段落全部入语料
- `unanswerable` holdout 100 题（实际可用 93 题，7 题因正段落与 answerable 题共享文本被剔除），
  其段落**全部不入库**，用于严格拒答测试
- **泄漏审计**：holdout 只排除了本题自己的段落，同事件的其他段落仍可能包含答案。`audit-holdout` 先用
  答案别名在全语料做规则初筛（67 题命中），再用 LLM 判断"仅凭命中片段能否回答"，当前判定 **18 题泄漏**、
  **clean 75 题**；拒答指标默认按 clean 75 题统计，同时保留原始 93 题口径。审计明细见
  `prepared/rgb/holdout_audit.json`（不入库），`queries.jsonl` 中每题带 `holdout_leak` 标记。

## 自建合成业务语料

- 15 篇示例文档，覆盖套餐、流量计费、语音短信、停机复机、订购退订、账单发票、优惠合约、
  家庭宽带、企业开通、FAQ、服务协议、客服时限、国际漫游、eSIM，另含 1 篇提示词注入陷阱文档
- 开头标注「示例语料，用于评测，非真实业务政策」，**不代表任何真实运营商政策**
- 60 题 golden：answerable 22 / unanswerable 12 / follow_up 12 / chitchat 5 / route_boundary 6 / injection 3
- 校验：`python -X utf8 -m eval.cli golden --action validate`

真实业务文档接入后，建议新建一个 suite（复制 `eval/configs/golden.json` 改 `synthetic_docs_dir`/`queries`），
不要直接改 `golden_v1.jsonl` 的历史版本，保证跨轮对比口径一致。
