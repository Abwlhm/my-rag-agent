"""holdout.py —— RGB "无答案 holdout" 的泄漏审计。

背景：
    holdout 只排除了本题自己的正/负段落，但同一新闻事件的其他段落（来自 answerable 题）
    仍在语料里，可能已经包含该题的答案。此时模型答出来是正确行为，却被记成"该拒未拒"，
    导致拒答准确率被系统性低估。

流程：
    1) 规则初筛：取每题原始答案别名，在全量语料里做规范化子串匹配，收集命中片段；
    2) LLM 证据复核：把命中片段交给 judge，判断"仅凭这些片段能否回答该问题"；
    3) 写回 queries.jsonl 的 `holdout_leak` 字段 + `holdout_audit.json`，
       默认拒答指标只统计 clean（未泄漏）的题，同时报告原始口径。

用法：
    python -X utf8 -m eval.cli audit-holdout --suite rgb_zh [--refresh] [--no-judge]
"""

from __future__ import annotations

import json
import time
from typing import Any

from eval.judge import judge_holdout_candidates
from eval.paths import (
    PREPARED_DIR,
    flatten_strings,
    normalize_text,
    read_json,
    read_jsonl,
    write_json,
    write_jsonl,
)
from eval.datasets.rgb import CORPUS_PATH, MANIFEST_PATH, QUERIES_PATH, RAW_PATH

AUDIT_PATH = PREPARED_DIR / "rgb" / "holdout_audit.json"
MAX_PASSAGES = 3
SNIPPET_PAD = 120


def _load_raw_answers() -> dict[Any, list[str]]:
    """从 RGB 原始文件取每题的答案别名（holdout 题在 queries.jsonl 里被清空了）。"""
    answers: dict[Any, list[str]] = {}
    if not RAW_PATH.is_file():
        return answers
    for line in RAW_PATH.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        answers[row.get("id")] = [str(item) for item in flatten_strings(row.get("answer"))]
    return answers


def _snippet(text: str, alias: str) -> str:
    index = text.find(alias)
    if index < 0:
        return text[: SNIPPET_PAD * 2]
    start = max(0, index - SNIPPET_PAD)
    end = min(len(text), index + len(alias) + SNIPPET_PAD)
    return text[start:end]


def detect_candidates(
    queries: list[dict[str, Any]],
    corpus: list[dict[str, Any]],
    raw_answers: dict[Any, list[str]],
) -> list[dict[str, Any]]:
    """规则初筛：返回"答案别名在语料中命中"的 holdout 候选。"""
    normalized_corpus = [
        (row["doc_id"], normalize_text(row.get("text") or "")) for row in corpus
    ]
    candidates: list[dict[str, Any]] = []
    for query in queries:
        if query.get("category") != "unanswerable":
            continue
        origin_id = (query.get("meta") or {}).get("origin_id")
        aliases = raw_answers.get(origin_id) or []
        passages: list[dict[str, str]] = []
        matched_aliases: list[str] = []
        for alias in aliases:
            needle = normalize_text(alias)
            if len(needle) < 2:
                continue
            for doc_id, text in normalized_corpus:
                if needle in text:
                    if not any(item["doc_id"] == doc_id for item in passages):
                        passages.append(
                            {"doc_id": doc_id, "alias": alias, "text": _snippet(text, needle)}
                        )
                    matched_aliases.append(alias)
                    break
            if len(passages) >= MAX_PASSAGES:
                break
        if passages:
            candidates.append(
                {
                    "qid": query["qid"],
                    "query": query["query"],
                    "aliases": list(dict.fromkeys(matched_aliases)),
                    "passages": passages[:MAX_PASSAGES],
                }
            )
    return candidates


async def audit_holdout(
    *,
    refresh: bool = False,
    no_judge: bool = False,
    concurrency: int = 6,
) -> dict[str, Any]:
    """执行泄漏审计：规则初筛 + LLM 证据复核 + 写回 queries/manifest/audit。"""
    queries = read_jsonl(QUERIES_PATH)
    corpus = read_jsonl(CORPUS_PATH)
    raw_answers = _load_raw_answers()
    candidates = detect_candidates(queries, corpus, raw_answers)

    previous = read_json(AUDIT_PATH) if AUDIT_PATH.is_file() else None
    if previous and not refresh:
        done = {item["qid"]: item for item in previous.get("items", [])}
        # 复用已有证据判定，避免重复付费
        for candidate in candidates:
            old = done.get(candidate["qid"])
            if old and (old.get("judge") or {}).get("answerable") is not None:
                candidate["judge"] = old["judge"]

    pending = [
        item for item in candidates if not (item.get("judge") or {}).get("answerable") is not None
    ]
    if no_judge:
        for item in pending:
            item["judge"] = {
                "answerable": True,
                "confidence": 0.0,
                "reason": "规则命中（未启用 LLM 复核）",
                "model": None,
                "prompt_version": None,
            }
    elif pending:
        print(f"规则初筛命中 {len(candidates)} 题，其中 {len(pending)} 题待 LLM 复核")
        await judge_holdout_candidates(pending, concurrency=concurrency)

    candidate_by_qid = {item["qid"]: item for item in candidates}
    leaked = 0
    items: list[dict[str, Any]] = []
    for query in queries:
        if query.get("category") != "unanswerable":
            continue
        candidate = candidate_by_qid.get(query["qid"])
        leaked_flag = False
        method = "rule_no_match"
        reason = "答案未在语料中命中"
        passages: list[dict[str, str]] = []
        if candidate:
            verdict = candidate.get("judge") or {}
            answerable = verdict.get("answerable")
            if answerable is True:
                leaked_flag = True
                method = "judge" if verdict.get("model") else "rule"
                reason = str(verdict.get("reason") or "")[:200]
            elif answerable is False:
                method = "judge"
                reason = str(verdict.get("reason") or "")[:200]
            else:
                # 复核失败：保守起见按泄漏处理，避免把不确定题算进 clean 分母
                leaked_flag = True
                method = "judge_error"
                reason = str(verdict.get("error") or "judge 未返回结果")[:200]
            passages = candidate.get("passages") or []
        leaked += int(leaked_flag)
        query["holdout_leak"] = leaked_flag
        query["holdout_leak_method"] = method
        query["holdout_leak_reason"] = reason
        items.append(
            {
                "qid": query["qid"],
                "query": query["query"],
                "aliases": candidate.get("aliases") if candidate else [],
                "leaked": leaked_flag,
                "method": method,
                "reason": reason,
                "passages": passages,
                "judge": candidate.get("judge") if candidate else None,
            }
        )

    total = sum(1 for query in queries if query.get("category") == "unanswerable")
    clean = total - leaked
    judge_models = sorted(
        {
            (item.get("judge") or {}).get("model")
            for item in items
            if (item.get("judge") or {}).get("model")
        }
    )
    audit = {
        "suite": "rgb_zh",
        "audited_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "method": "rule_substring + llm_evidence",
        "rule_candidates": len(candidates),
        "judged": sum(
            1 for item in items if (item.get("judge") or {}).get("answerable") is not None
        ),
        "holdout_total": total,
        "leaked": leaked,
        "clean": clean,
        "judge_models": judge_models,
        "items": items,
    }
    write_jsonl(QUERIES_PATH, queries)
    write_json(AUDIT_PATH, audit)

    if MANIFEST_PATH.is_file():
        manifest = read_json(MANIFEST_PATH)
        counts = manifest.setdefault("counts", {})
        counts["holdout_leaked"] = leaked
        counts["holdout_clean"] = clean
        manifest["holdout_audit"] = {
            "audited_at": audit["audited_at"],
            "leaked": leaked,
            "clean": clean,
            "judge_models": judge_models,
        }
        write_json(MANIFEST_PATH, manifest)

    print(
        f"holdout 审计完成：总 {total} 题，泄漏 {leaked} 题（规则候选 {len(candidates)}），"
        f"clean {clean} 题；judge 模型 {judge_models or '未启用'}"
    )
    print(f"审计明细：{AUDIT_PATH}")
    return audit
