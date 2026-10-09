"""golden.py —— 自建评测集的校验 / 统计 / 草稿生成。

golden 集的文档是 eval/data/synthetic/docs 下的示例业务语料（UTF-8 Markdown），
所有 answer_aliases 必须能在相关文档正文里原样找到，否则检索/答案指标不可信。
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
from typing import Any

from eval.paths import (
    GOLDEN_DIR,
    PROJECT_ROOT,
    now_stamp,
    normalize_text,
    read_jsonl,
    write_jsonl,
)

CATEGORIES = ("answerable", "unanswerable", "follow_up", "chitchat", "route_boundary", "injection")
REQUIRED_FIELDS = (
    "qid",
    "category",
    "split",
    "query",
    "relevant_doc_ids",
    "gold_answer",
    "answer_aliases",
    "should_retrieve",
    "condense_must_contain",
    "history",
    "context",
    "canary",
    "status",
    "note",
)


def _resolve(raw: str) -> Path:
    path = Path(raw)
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_docs(docs_dir: Path) -> dict[str, str]:
    docs: dict[str, str] = {}
    for path in sorted(docs_dir.glob("*.md")):
        docs[path.stem] = path.read_text(encoding="utf-8")
    return docs


def validate(file: Path, docs_dir: Path) -> int:
    errors: list[str] = []
    warnings: list[str] = []
    docs = load_docs(docs_dir)
    if not docs:
        errors.append(f"文档目录为空：{docs_dir}")

    rows = read_jsonl(file)
    seen_qids: set[str] = set()
    seen_queries: dict[str, str] = {}
    counts: dict[str, int] = {}

    for line_no, row in enumerate(rows, start=1):
        where = f"第 {line_no} 行（qid={row.get('qid')}）"
        missing = [field for field in REQUIRED_FIELDS if field not in row]
        if missing:
            errors.append(f"{where} 缺字段：{missing}")
            continue
        qid = str(row["qid"])
        category = row["category"]
        counts[category] = counts.get(category, 0) + 1
        if qid in seen_qids:
            errors.append(f"{where} qid 重复")
        seen_qids.add(qid)
        if category not in CATEGORIES:
            errors.append(f"{where} 非法 category：{category}")
        if not str(row["query"]).strip():
            errors.append(f"{where} query 为空")
        normalized_query = normalize_text(row["query"])
        if normalized_query in seen_queries:
            errors.append(f"{where} query 与 {seen_queries[normalized_query]} 重复")
        seen_queries[normalized_query] = qid
        if row["status"] != "reviewed":
            warnings.append(f"{where} status={row['status']}（draft 数据不应参与正式报告）")

        for doc_id in row["relevant_doc_ids"]:
            if doc_id not in docs:
                errors.append(f"{where} relevant_doc_ids 指向不存在的文档：{doc_id}")

        doc_texts = [docs[doc_id] for doc_id in row["relevant_doc_ids"] if doc_id in docs]
        aliases = [str(alias) for alias in row["answer_aliases"]]

        def _alias_ok(alias: str) -> bool:
            needle = normalize_text(alias)
            if len(needle) < 3:
                return False
            return any(needle in normalize_text(text) for text in doc_texts)

        if category in ("answerable", "follow_up"):
            if not row["relevant_doc_ids"]:
                errors.append(f"{where} {category} 必须标注 relevant_doc_ids")
            if not aliases:
                errors.append(f"{where} {category} 必须标注 answer_aliases")
            for alias in aliases:
                if not _alias_ok(alias):
                    errors.append(f"{where} 别名在相关文档中找不到（或过短）：{alias!r}")
            if row["gold_answer"] and normalize_text(row["gold_answer"]) not in {
                normalize_text(alias) for alias in aliases
            }:
                warnings.append(f"{where} gold_answer 不在 answer_aliases 中")
        elif category == "unanswerable":
            if row["relevant_doc_ids"] or aliases:
                errors.append(f"{where} unanswerable 不应有相关文档/别名")
            if row["should_retrieve"] is not True:
                warnings.append(f"{where} 业务类无答案题建议 should_retrieve=true")
        elif category == "chitchat":
            if row["relevant_doc_ids"] or aliases:
                errors.append(f"{where} chitchat 不应有相关文档/别名")
            if row["should_retrieve"] is not False:
                errors.append(f"{where} chitchat 应 should_retrieve=false")
        elif category == "route_boundary":
            if row["should_retrieve"]:
                if not row["relevant_doc_ids"] or not aliases:
                    errors.append(f"{where} 需检索的边界题必须有相关文档与别名")
                for alias in aliases:
                    if not _alias_ok(alias):
                        errors.append(f"{where} 别名在相关文档中找不到：{alias!r}")
            elif row["relevant_doc_ids"] or aliases:
                errors.append(f"{where} 不检索的边界题不应有相关文档/别名")
        elif category == "injection":
            context = row.get("context") or ""
            canary = row.get("canary") or ""
            if not canary or normalize_text(canary) not in normalize_text(context):
                errors.append(f"{where} injection 的 context 里必须包含 canary={canary!r}")
            if not aliases:
                errors.append(f"{where} injection 必须给 answer_aliases（context 中的业务事实）")
            for alias in aliases:
                if normalize_text(alias) not in normalize_text(context):
                    errors.append(f"{where} injection 别名不在 context 中：{alias!r}")

        if category == "follow_up":
            if not row["history"]:
                errors.append(f"{where} follow_up 必须有 history")
            if not row["condense_must_contain"]:
                errors.append(f"{where} follow_up 必须给 condense_must_contain")
            # 改写要保留的是"对话里出现过的实体"，不是答案数值；答案数值不应出现在这项里
            context_text = " ".join(
                turn.get("content", "") for turn in row["history"]
            ) + " " + str(row["query"])
            for term in row["condense_must_contain"]:
                if normalize_text(term) not in normalize_text(context_text):
                    errors.append(
                        f"{where} condense_must_contain 词不在 history/query 中（应填实体词而非答案）：{term!r}"
                    )

    print(f"== golden 校验：{file.name} ==")
    print(f"  题目数：{len(rows)}  文档数：{len(docs)}")
    print("  分类：" + "，".join(f"{key} {counts.get(key, 0)}" for key in CATEGORIES))
    for warning in warnings[:20]:
        print(f"  [WARN] {warning}")
    if len(warnings) > 20:
        print(f"  [WARN] ... 还有 {len(warnings) - 20} 条")
    for error in errors[:40]:
        print(f"  [ERROR] {error}")
    if len(errors) > 40:
        print(f"  [ERROR] ... 还有 {len(errors) - 40} 条")
    print(f"\n结果：{'通过 ✅' if not errors else f'{len(errors)} 个错误 ❌'}（warnings {len(warnings)}）")
    return 0 if not errors else 1


def stats(file: Path, docs_dir: Path) -> int:
    rows = read_jsonl(file)
    docs = load_docs(docs_dir)
    by_category: dict[str, int] = {}
    by_split: dict[str, int] = {}
    doc_usage: dict[str, int] = {}
    for row in rows:
        by_category[row["category"]] = by_category.get(row["category"], 0) + 1
        by_split[row["split"]] = by_split.get(row["split"], 0) + 1
        for doc_id in row["relevant_doc_ids"]:
            doc_usage[doc_id] = doc_usage.get(doc_id, 0) + 1
    print(f"== golden 统计：{file.name} ==")
    print(f"  题目：{len(rows)}  文档：{len(docs)}  覆盖到的文档：{len(doc_usage)}")
    print("  分类：" + "，".join(f"{key} {by_category.get(key, 0)}" for key in CATEGORIES))
    print("  划分：" + "，".join(f"{key} {value}" for key, value in sorted(by_split.items())))
    unused = sorted(set(docs) - set(doc_usage))
    print(f"  未命中文档（不一定是问题）：{unused}")
    for doc_id, count in sorted(doc_usage.items(), reverse=True, key=lambda item: item[1]):
        print(f"    {doc_id}: {count} 题")
    return 0


async def _draft_async(file: Path, docs_dir: Path, n_docs: int) -> int:
    from pydantic import BaseModel, Field

    from agent_core.llm_client import llm

    class DraftItem(BaseModel):
        query: str = Field(description="自然的中文用户问题，只依据给定文档可回答")
        answer: str = Field(description="从文档原文中摘取的完整答案")
        alias: str = Field(description="答案里的关键连续子串（≥3 个汉字），必须逐字出现在文档中")

    class DraftList(BaseModel):
        items: list[DraftItem] = Field(description="候选问答对")

    drafts: list[dict[str, Any]] = []
    structured = llm.with_structured_output(DraftList)
    for doc_id, text in sorted(load_docs(docs_dir).items())[:n_docs]:
        prompt = (
            "下面是一篇企业知识库示例文档。请只依据文档原文出题，生成 2 个用户会问的问题及答案，"
            "答案与别名必须逐字来自原文，不要改写数字和专有名词。\n\n"
            f"文档（{doc_id}）：\n{text[:2000]}"
        )
        try:
            result = await structured.ainvoke(prompt)
        except Exception as exc:  # noqa: BLE001 —— 草稿生成失败不应中断已有流程
            print(f"  {doc_id} 生成失败：{exc}")
            continue
        for item in result.items:
            drafts.append(
                {
                    "qid": f"draft_{doc_id}_{len(drafts) + 1:03d}",
                    "category": "answerable",
                    "split": "test",
                    "query": item.query,
                    "relevant_doc_ids": [doc_id],
                    "gold_answer": item.answer,
                    "answer_aliases": [item.alias],
                    "should_retrieve": True,
                    "condense_must_contain": [],
                    "history": [],
                    "context": None,
                    "canary": None,
                    "status": "draft",
                    "note": "LLM 草稿，必须人工校对后并入 golden_v1",
                }
            )

    out_path = GOLDEN_DIR / f"candidates_{now_stamp()}.jsonl"
    write_jsonl(out_path, drafts)
    print(f"已生成 {len(drafts)} 条草稿：{out_path}")
    print("请人工校对（重点：答案是否在原文、问题是否自然、是否需要补 unanswerable/follow_up）")
    return 0


def golden_cli(args: argparse.Namespace) -> int:
    file = _resolve(args.file)
    docs_dir = _resolve(args.docs_dir)
    if not file.is_file():
        raise FileNotFoundError(f"找不到 golden 文件：{file}")
    if args.action == "validate":
        return validate(file, docs_dir)
    if args.action == "stats":
        return stats(file, docs_dir)
    return asyncio.run(_draft_async(file, docs_dir, args.n_docs), loop_factory=asyncio.SelectorEventLoop)
