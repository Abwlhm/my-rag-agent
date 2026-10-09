"""config.py —— suite 配置、运行时参数注入、配置快照与成本估算。

为什么用"导入后原地替换"而不是改环境变量：
项目各模块在 import 时执行 `load_dotenv(override=True)`，会再用 .env 覆盖进程环境变量，
所以"先设 os.environ 再 import"是无效的。评测侧统一在 import 之后替换模块级全局量，
这样既不改 .env，也能让 meta.json 精确记录本轮真实生效的参数。
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from eval.paths import (
    CONFIGS_DIR,
    PRICES_PATH,
    PROJECT_ROOT,
    THRESHOLDS_PATH,
    read_json,
)

# suite 配置缺省值：单个 suite 文件只写差异项
_SUITE_DEFAULTS: dict[str, Any] = {
    "milvus_db": "rag_eval",
    "default_mode": "retrieve",
    "layers": ["retrieval", "rerank", "generation"],
    "has_route_labels": False,
    "generation_limit": 200,
    "perf_limit": 100,
}
# 评测默认只看 test 划分，dev 只用于扫描调参，避免"用调参集报成绩"
_DEFAULT_SPLIT = "test"


def load_suite(name: str) -> dict[str, Any]:
    path = CONFIGS_DIR / f"{name}.json"
    if not path.is_file():
        raise FileNotFoundError(f"找不到 suite 配置：{path}")
    cfg = {**_SUITE_DEFAULTS, **read_json(path)}
    cfg["name"] = name
    for key in ("queries", "corpus", "manifest", "synthetic_docs_dir", "injection"):
        if cfg.get(key):
            cfg[key] = str((PROJECT_ROOT / cfg[key]).resolve())
    cfg.setdefault("split", _DEFAULT_SPLIT)
    return cfg


def load_thresholds() -> dict[str, Any]:
    return read_json(THRESHOLDS_PATH)


def load_prices() -> dict[str, Any]:
    if not PRICES_PATH.is_file():
        return {"verified": False}
    return read_json(PRICES_PATH)


def apply_overrides(
    *,
    milvus_db: str | None = None,
    collection: str | None = None,
    top_n: int | None = None,
    score_threshold: float | None = None,
    route_backend: str | None = None,
    candidate_limit: int | None = None,
) -> dict[str, Any]:
    """在已 import 的项目模块上原地替换参数；返回实际生效的变更，写入 meta.json。

    candidate_limit 目前不影响生产代码（`db/milvus/client.py` 里两路召回数硬编码 30），
    仅记录到快照，供报告说明"召回上限"口径。
    """
    applied: dict[str, Any] = {}

    from db.milvus import client as milvus

    if milvus_db:
        milvus.db_name = milvus_db
        applied["milvus_db"] = milvus_db
    if collection:
        milvus.collection_name = collection
        applied["collection"] = collection
    if milvus_db or collection:
        # 集合适配缓存要失效，否则 ensure_docs_collection() 会直接返回旧库的"已就绪"
        milvus._ready = False

    if top_n is not None or score_threshold is not None:
        from rag_component import rerank

        current = rerank.compressor
        rerank.compressor = rerank.SiliconFlowRerank(
            top_n=current.top_n if top_n is None else int(top_n),
            score_threshold=(
                current.score_threshold if score_threshold is None else float(score_threshold)
            ),
        )
        applied["top_n"] = rerank.compressor.top_n
        applied["score_threshold"] = rerank.compressor.score_threshold

    if route_backend:
        from agent_core import rag_agent

        rag_agent.ROUTE_BACKEND = route_backend.lower()
        applied["route_backend"] = rag_agent.ROUTE_BACKEND

    if candidate_limit is not None:
        applied["candidate_limit"] = int(candidate_limit)

    return applied


async def ensure_eval_backend(*, require_nonempty: bool = True) -> int:
    """把 Milvus 客户端真正切到评测库/集合。

    注意：生产 `retrieve()` 内部不会调 `ensure_docs_collection()`（线上靠上传阶段切库），
    所以评测进程必须显式做一次切库，否则会继续用 .env 里的生产库（rag_demo.docs）。
    """
    from db.milvus import client as milvus

    await milvus.ensure_docs_collection()
    count = await milvus.count_chunks()
    if require_nonempty and count == 0:
        raise RuntimeError(
            f"评测集合 {milvus.db_name}.{milvus.collection_name} 为空；"
            "请先运行 `python -X utf8 -m eval.cli build-corpus --suite <suite>`"
        )
    return count


def _production_candidate_limit() -> int | None:
    """读取生产代码当前生效的"交给精排的候选数"，避免评测口径与代码/配置漂移。"""
    try:
        from rag_component import pipeline

        return int(pipeline.RETRIEVE_CANDIDATE_LIMIT)
    except Exception:
        return None


def effective_config() -> dict[str, Any]:
    """读取当前进程内真实生效的配置（用于 meta.json 与报告）。"""
    from agent_core import rag_agent
    from db.milvus import client as milvus
    from rag_component import pipeline, rerank, splitter

    splitter_obj = splitter.text_splitter
    chunk_size = getattr(splitter_obj, "chunk_size", None) or getattr(
        splitter_obj, "_chunk_size", None
    )
    chunk_overlap = getattr(splitter_obj, "chunk_overlap", None) or getattr(
        splitter_obj, "_chunk_overlap", None
    )

    return {
        "milvus_uri": milvus.MILVUS_URI,
        "milvus_db": milvus.db_name,
        "collection": milvus.collection_name,
        "embedding_model": os.getenv("SiliconFlow_Embedding_MODEL"),
        "embedding_dim": milvus.Embedding_DIM,
        "rerank_model": os.getenv("SiliconFlow_Reranker_MODEL"),
        "top_n": getattr(rerank.compressor, "top_n", None),
        "score_threshold": getattr(rerank.compressor, "score_threshold", None),
        "llm_model": os.getenv("DeepSeek_MODEL"),
        "llm_temperature": float(os.getenv("LLM_TEMPERATURE", "0.2")),
        "route_backend": rag_agent.ROUTE_BACKEND,
        "jev_route_threshold": rag_agent.JEV_ROUTE_THRESHOLD,
        "condense_max_turns": rag_agent.CONDENSE_MAX_TURNS,
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        # 以下两个是生产代码里的硬编码值，快照里显式记录，避免报告口径含糊
        "hybrid_candidate_limit": 30,
        "production_rerank_candidates": _production_candidate_limit(),
        # 超时/重试（第 2 轮）：超时路径会降级，报告里要能看出当轮用的是多少
        "embed_timeout_seconds": pipeline.EMBED_TIMEOUT_SECONDS,
        "embed_max_retries": pipeline.EMBED_MAX_RETRIES,
        "milvus_search_timeout_seconds": milvus.MILVUS_SEARCH_TIMEOUT_SECONDS,
        "rerank_timeout_seconds": getattr(rerank.compressor, "timeout", None),
        "rerank_max_retries": getattr(rerank.compressor, "max_retries", None),
        "llm_timeout_seconds": float(os.getenv("LLM_TIMEOUT_SECONDS", "60")),
        "llm_max_retries": int(os.getenv("LLM_MAX_RETRIES", "1")),
    }


def estimate_cost_cny(prompt_tokens: int, completion_tokens: int) -> float | None:
    """按 prices.json 估算单次 LLM 调用成本；单价未填（0）时返回 None，不伪造金额。"""
    prices = load_prices().get("llm") or {}
    in_price = float(prices.get("input_cny_per_mtok") or 0.0)
    out_price = float(prices.get("output_cny_per_mtok") or 0.0)
    if in_price <= 0 and out_price <= 0:
        return None
    return prompt_tokens / 1_000_000 * in_price + completion_tokens / 1_000_000 * out_price


def project_rel(path: Path | str) -> str:
    """把绝对路径转成项目根目录下的相对路径（报告里可读、不泄露本机路径）。"""
    try:
        return Path(path).resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(path)
