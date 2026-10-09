"""observations.py —— 检索/精排原始观测的抓取与缓存（一次抓取、多次分析）。

为什么缓存：检索与精排分数只跟"语料+模型+候选数"有关，跟 top_n/阈值无关。
一次请求把精排 top-30 的分数全拿回来，后续改阈值/条数就能完全离线重算，
迭代时不需要再花 API 费用。
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from eval.async_utils import gather_limited, retry_async
from eval.paths import CACHE_DIR, read_json, read_jsonl, sha256_json, write_json

OBS_LIMIT = 30  # 每路召回的候选 chunk 数（与生产 db/milvus/client.py 里的 30 对齐）
RERANK_POOL = 30  # 精排一次打分的候选数（>= 生产 top_n，便于离线扫描）
OBS_VERSION = 2  # 观测格式版本：改动字段后自增，自动让旧缓存失效
SNIPPET_CHARS = 220


def observation_key(
    suite_cfg: dict[str, Any],
    queries: list[dict[str, Any]],
    *,
    limit: int = OBS_LIMIT,
    rerank_pool: int = RERANK_POOL,
) -> str:
    from eval.config import effective_config

    cfg = effective_config()
    return sha256_json(
        {
            "obs_version": OBS_VERSION,
            "suite": suite_cfg["name"],
            "milvus_db": cfg["milvus_db"],
            "collection": cfg["collection"],
            "embedding_model": cfg["embedding_model"],
            "rerank_model": cfg["rerank_model"],
            "limit": limit,
            "rerank_pool": rerank_pool,
            "queries": [
                {"qid": row["qid"], "query": row["query"]} for row in queries
            ],
        }
    )[:16]


def cache_dir(key: str) -> Path:
    return CACHE_DIR / key


def _chunk_fields(chunk: dict[str, Any]) -> dict[str, Any]:
    entity = chunk.get("entity") or {}
    metadata = entity.get("metadata") or {}
    chunk_id = entity.get("id") or chunk.get("id")
    doc_id = metadata.get("doc_id")
    if not doc_id and isinstance(chunk_id, str):
        doc_id = chunk_id.rsplit("_", 1)[0]
    return {
        "chunk_id": chunk_id,
        "doc_id": doc_id,
        "source": entity.get("source") or metadata.get("source"),
        "score": chunk.get("distance"),
        # 保存全文而不是截断：chunk 级判定需要检查答案片段是否真的进了上下文
        "text": entity.get("text") or "",
    }


async def _observe_one(
    row: dict[str, Any],
    *,
    limit: int,
    pool: int,
    reranker,
) -> dict[str, Any]:
    from langchain_core.documents import Document

    from rag_component.pipeline import retrieve_from_vector_db

    query = row["query"]
    record: dict[str, Any] = {
        "qid": row["qid"],
        "category": row.get("category"),
        "split": row.get("split"),
        "query": query,
        "retrieved": [],
        "rerank": [],
        "error": None,
    }
    try:
        chunks = await retry_async(
            lambda: retrieve_from_vector_db(query, limit=limit), label=f"retrieve[{row['qid']}]"
        )
        record["retrieved"] = [
            {"rank": rank, **_chunk_fields(chunk)} for rank, chunk in enumerate(chunks, start=1)
        ]
        if not chunks:
            return record

        docs = [
            Document(
                page_content=(chunk.get("entity") or {}).get("text") or "",
                metadata={
                    "chunk_id": (chunk.get("entity") or {}).get("id"),
                    "doc_id": _chunk_fields(chunk)["doc_id"],
                },
            )
            for chunk in chunks
        ]
        reranked = await retry_async(
            lambda: reranker.acompress_documents(docs, query), label=f"rerank[{row['qid']}]"
        )
        record["rerank"] = [
            {
                "rank": rank,
                "chunk_id": document.metadata.get("chunk_id"),
                "doc_id": document.metadata.get("doc_id"),
                "score": float(document.metadata.get("relevance_score") or 0.0),
                "text": document.page_content[:SNIPPET_CHARS],
            }
            for rank, document in enumerate(reranked, start=1)
        ]
    except Exception as exc:  # noqa: BLE001 —— 单题失败不拖垮整轮，报告里会统计失败率
        record["error"] = f"{type(exc).__name__}: {exc}"
    return record


async def collect_observations(
    suite_cfg: dict[str, Any],
    all_queries: list[dict[str, Any]],
    *,
    wanted: list[dict[str, Any]] | None = None,
    limit: int = OBS_LIMIT,
    rerank_pool: int = RERANK_POOL,
    concurrency: int = 4,
    refresh: bool = False,
    offline: bool = False,
) -> tuple[dict[str, dict[str, Any]], str]:
    """抓取/复用观测。缓存 key 只由"全套查询 + 语料 + 模型"决定，与本次跑哪个 split 无关，
    因此 dev 扫描与 test 报告共用同一份缓存；wanted 只决定本次要补齐哪些题。"""
    key = observation_key(suite_cfg, all_queries, limit=limit, rerank_pool=rerank_pool)
    directory = cache_dir(key)
    obs_path = directory / "observations.jsonl"
    wanted = all_queries if wanted is None else wanted

    existing: dict[str, dict[str, Any]] = {}
    if obs_path.is_file():
        for row in read_jsonl(obs_path):
            # 失败记录不当作"已完成"，下次运行自动重试
            if row.get("qid") and not row.get("error"):
                existing[row["qid"]] = row
        print(f"观测缓存：{len(existing)} 条（{obs_path}）")
    elif offline or refresh:
        raise FileNotFoundError(f"没有观测缓存，无法离线/刷新：{obs_path}")

    todo = [row for row in wanted if refresh or row["qid"] not in existing]
    if offline and todo:
        raise RuntimeError(f"离线模式缺少 {len(todo)} 条观测，请去掉 --offline 重新抓取")

    if todo:
        from rag_component.rerank import SiliconFlowRerank

        # 观测阶段刻意用 top_n=pool / 阈值 0：拿到全量分数，生产等效结果由 retrieval.py 离线重算
        reranker = SiliconFlowRerank(top_n=rerank_pool, score_threshold=0.0)
        directory.mkdir(parents=True, exist_ok=True)
        write_json(
            directory / "meta.json",
            {
                "key": key,
                "suite": suite_cfg["name"],
                "limit": limit,
                "rerank_pool": rerank_pool,
                "n_queries_all": len(all_queries),
                "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "todo": len(todo),
            },
        )
        started = time.perf_counter()
        done = 0

        async def run_one(row: dict[str, Any]) -> dict[str, Any]:
            return await _observe_one(row, limit=limit, pool=rerank_pool, reranker=reranker)

        # 分批 gather，既能限并发，也能边跑边落盘（中断后可 --resume 复用）
        batch_size = max(1, concurrency * 4)
        for start in range(0, len(todo), batch_size):
            part = todo[start : start + batch_size]
            records = await gather_limited(
                [lambda row=row: run_one(row) for row in part], concurrency
            )
            with obs_path.open("a", encoding="utf-8") as fp:
                for record in records:
                    fp.write(json.dumps(record, ensure_ascii=False))
                    fp.write("\n")
                    existing[record["qid"]] = record
            done += len(records)
            elapsed = time.perf_counter() - started
            print(f"  观测进度 {done}/{len(todo)}（{elapsed:.1f}s）")
    return existing, key


def load_observations(suite_cfg: dict[str, Any], queries: list[dict[str, Any]]) -> tuple[dict[str, dict[str, Any]], str]:
    key = observation_key(suite_cfg, queries)
    obs_path = cache_dir(key) / "observations.jsonl"
    if not obs_path.is_file():
        raise FileNotFoundError(f"找不到观测缓存：{obs_path}（先跑 run 或 sweep 的抓取阶段）")
    rows = read_jsonl(obs_path)
    return {row["qid"]: row for row in rows}, key
