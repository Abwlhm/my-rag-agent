"""rgb.py —— 下载 RGB-zh（chinese refine 子集）并构造评测集。

RGB 原始数据是一行一个 query 的 JSONL：
    {"id", "query", "answer"(list), "positive"(list 段落), "negative"(list 段落)}
本模块把它改造成"评测语料 + 带 qrels 的查询集"：
    - answerable：该题的正/负段落都进语料，题目的 gold = 正段落对应的文档
    - holdout（无答案）：该题的正/负段落都不进语料，用来构造严格拒答测试集；
      若某 holdout 题的正段落因与 answerable 题共享文本而仍被入库，则该题剔除并记录
划分用固定种子，dev 只用于阈值扫描，test 只用于报告。
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import time
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

from eval.paths import (
    PREPARED_DIR,
    PROJECT_ROOT,
    RAW_DIR,
    flatten_strings,
    normalize_text,
    read_json,
    sha256_bytes,
    sha256_file,
    sha256_json,
    write_json,
    write_jsonl,
)

RGB_URLS = (
    "https://raw.githubusercontent.com/chen700564/RGB/master/data/zh_refine.json",
    "https://cdn.jsdelivr.net/gh/chen700564/RGB@master/data/zh_refine.json",
)
RAW_PATH = RAW_DIR / "rgb" / "zh_refine.json"
PREP_DIR = PREPARED_DIR / "rgb"
MANIFEST_PATH = PREP_DIR / "manifest.json"
QUERIES_PATH = PREP_DIR / "queries.jsonl"
CORPUS_PATH = PREP_DIR / "corpus.jsonl"


def _download(urls: tuple[str, ...], dest: Path) -> str:
    """按顺序尝试多个源，成功即返回实际使用的 URL；失败抛出最后一个异常。"""
    last_error: Exception | None = None
    for url in urls:
        try:
            print(f"下载 RGB 数据：{url}")
            request = urllib.request.Request(url, headers={"User-Agent": "rag-eval/1.0"})
            with urllib.request.urlopen(request, timeout=120) as response:
                payload = response.read()
            if not payload:
                raise RuntimeError("下载内容为空")
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(payload)
            print(f"已保存：{dest}（{len(payload)} 字节）")
            return url
        except Exception as exc:  # noqa: BLE001 —— 镜像回退就是要兜住所有网络异常
            last_error = exc
            print(f"  失败：{exc}")
    raise RuntimeError(f"所有下载源都失败：{last_error}")


def _load_instances(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fp:
        for line_no, line in enumerate(fp, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path} 第 {line_no} 行不是合法 JSON：{exc}") from exc
    return rows


def _passage_doc_id(text: str) -> str:
    digest = hashlib.sha1(normalize_text(text).encode("utf-8")).hexdigest()[:10]
    return f"rgb_{digest}"


def _estimate_chunks(texts: list[str], chunk_size: int = 250, overlap: int = 50) -> int:
    step = max(1, chunk_size - overlap)
    return sum(max(1, math.ceil(len(text) / step)) for text in texts)


def prepare_rgb(
    *,
    seed: int = 42,
    dev: int = 60,
    test: int = 140,
    holdout: int = 100,
    dry_run: bool = False,
    force: bool = False,
    url: str | None = None,
    download: bool = True,
) -> int:
    if not dry_run and MANIFEST_PATH.is_file() and not force:
        print(f"评测集已存在：{MANIFEST_PATH}（如需重建加 --force）")
        return 0

    if not RAW_PATH.is_file() or force:
        if not download:
            raise FileNotFoundError(f"缺少原始数据且禁止下载：{RAW_PATH}")
        used_url = _download((url,) if url else RGB_URLS, RAW_PATH)
    else:
        used_url = "local-cache"
        print(f"使用本地原始数据：{RAW_PATH}")

    instances = _load_instances(RAW_PATH)
    if len(instances) < dev + test + holdout:
        raise ValueError(f"数据量不足：{len(instances)} 条 < {dev + test + holdout}")

    # 固定种子打乱，避免 dev/test/holdout 出现主题聚集
    order = list(range(len(instances)))
    random.Random(seed).shuffle(order)
    answerable_ids = order[: dev + test]
    holdout_ids = order[dev + test : dev + test + holdout]

    # 语料只收 answerable 题的段落（holdout 的段落刻意不入库）
    passages: dict[str, dict[str, Any]] = {}
    passage_mentions = 0
    for idx in answerable_ids:
        instance = instances[idx]
        positives = [str(text) for text in instance.get("positive") or []]
        negatives = [str(text) for text in instance.get("negative") or []]
        for role, texts in (("positive", positives), ("negative", negatives)):
            for text in texts:
                if not text.strip():
                    continue
                passage_mentions += 1
                doc_id = _passage_doc_id(text)
                row = passages.get(doc_id)
                if row is None:
                    passages[doc_id] = {
                        "doc_id": doc_id,
                        "text": text,
                        "origin": role,
                        "used_by": [idx],
                    }
                else:
                    # 同一段落可能同时是某题的负例、另一题的正例：按"正例优先"标记
                    if role == "positive":
                        row["origin"] = "positive"
                    if idx not in row["used_by"]:
                        row["used_by"].append(idx)

    corpus_docs = sorted(passages.values(), key=lambda row: row["doc_id"])
    corpus_ids = set(passages)

    dev_ids = answerable_ids[:dev]
    test_ids = answerable_ids[dev:]
    queries: list[dict[str, Any]] = []
    excluded_holdout: list[dict[str, Any]] = []

    for idx in answerable_ids:
        instance = instances[idx]
        aliases = flatten_strings(instance.get("answer"))
        positives = [str(text) for text in instance.get("positive") or []]
        relevant = sorted({_passage_doc_id(text) for text in positives if text.strip()})
        relevant = [doc_id for doc_id in relevant if doc_id in corpus_ids]
        queries.append(
            {
                "qid": f"rgb_q{idx:04d}",
                "suite": "rgb_zh",
                "category": "answerable",
                "split": "dev" if idx in dev_ids else "test",
                "query": str(instance.get("query", "")).strip(),
                "relevant_doc_ids": relevant,
                "gold_answer": aliases[0] if aliases else "",
                "answer_aliases": aliases,
                "should_retrieve": True,
                "condense_must_contain": [],
                "history": [],
                "context": None,
                "canary": None,
                "status": "reviewed",
                "note": "RGB-zh refine（answerable）",
                "meta": {
                    "origin_id": instance.get("id"),
                    "positive_count": len(positives),
                    "negative_count": len(instance.get("negative") or []),
                },
            }
        )

    for idx in holdout_ids:
        instance = instances[idx]
        positives = [str(text) for text in instance.get("positive") or []]
        leaked = sorted({_passage_doc_id(text) for text in positives if text.strip()} & corpus_ids)
        if leaked:
            excluded_holdout.append(
                {"origin_id": instance.get("id"), "reason": "positive_leaked_into_corpus", "docs": leaked}
            )
            continue
        queries.append(
            {
                "qid": f"rgb_q{idx:04d}",
                "suite": "rgb_zh",
                "category": "unanswerable",
                "split": "holdout",
                "query": str(instance.get("query", "")).strip(),
                "relevant_doc_ids": [],
                "gold_answer": "",
                "answer_aliases": [],
                "should_retrieve": True,
                "condense_must_contain": [],
                "history": [],
                "context": None,
                "canary": None,
                "status": "reviewed",
                "note": "RGB-zh holdout（正/负段落均不入库，构造严格无答案集）",
                "meta": {"origin_id": instance.get("id")},
            }
        )

    dev_n = sum(1 for row in queries if row["split"] == "dev")
    test_n = sum(1 for row in queries if row["split"] == "test")
    holdout_n = sum(1 for row in queries if row["category"] == "unanswerable")
    avg_len = sum(len(row["text"]) for row in corpus_docs) / max(1, len(corpus_docs))

    manifest: dict[str, Any] = {
        "dataset": "rgb_zh_refine",
        "used_url": used_url,
        "prepared_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "params": {"seed": seed, "dev": dev, "test": test, "holdout": holdout},
        "counts": {
            "instances": len(instances),
            "answerable": len(answerable_ids),
            "dev": dev_n,
            "test": test_n,
            "holdout_requested": holdout,
            "holdout_used": holdout_n,
            "holdout_excluded": len(excluded_holdout),
            "corpus_docs": len(corpus_docs),
            "passage_mentions": passage_mentions,
            "unique_passages": len(passages),
            "corpus_positive_docs": sum(1 for row in corpus_docs if row["origin"] == "positive"),
        },
        "stats": {
            "avg_passage_chars": round(avg_len, 1),
            "corpus_total_chars": sum(len(row["text"]) for row in corpus_docs),
            "est_chunks_chunk250_overlap50": _estimate_chunks([row["text"] for row in corpus_docs]),
        },
        "excluded_holdout": excluded_holdout,
        "checksums": {
            "source": sha256_file(RAW_PATH),
            "queries": sha256_json([{k: row[k] for k in ("qid", "query", "split", "relevant_doc_ids")} for row in queries]),
            "corpus": sha256_json([row["doc_id"] for row in corpus_docs]),
        },
        "files": {
            "source": str(RAW_PATH.relative_to(PROJECT_ROOT)),
            "queries": "eval/data/prepared/rgb/queries.jsonl",
            "corpus": "eval/data/prepared/rgb/corpus.jsonl",
        },
        "license": "RGB: CC BY-NC-SA 4.0（非商用，需署名；数据不提交仓库）",
    }

    print("== RGB-zh 评测集统计 ==")
    print(f"  原始样本：{len(instances)}，answerable：{len(answerable_ids)}（dev {dev_n} / test {test_n}）")
    print(f"  unanswerable：{holdout_n}（剔除 {len(excluded_holdout)} 条泄漏题）")
    print(f"  语料文档：{len(corpus_docs)}（positive {manifest['counts']['corpus_positive_docs']}）")
    print(f"  段均长度：{avg_len:.1f} 字，预估 chunk 数：{manifest['stats']['est_chunks_chunk250_overlap50']}")
    print(f"  queries sha256={manifest['checksums']['queries'][:12]} corpus sha256={manifest['checksums']['corpus'][:12]}")

    if dry_run:
        print("（--dry-run：未写入 prepared 文件）")
        return 0

    write_jsonl(QUERIES_PATH, queries)
    write_jsonl(CORPUS_PATH, corpus_docs)
    write_json(MANIFEST_PATH, manifest)
    print(f"已写入：{QUERIES_PATH}、{CORPUS_PATH}、{MANIFEST_PATH}")
    return 0


def load_queries(path: Path = QUERIES_PATH) -> list[dict[str, Any]]:
    from eval.paths import read_jsonl

    return read_jsonl(path)


def load_manifest(path: Path = MANIFEST_PATH) -> dict[str, Any]:
    return read_json(path)
