"""retrieval.py —— 检索层 / 精排阈值层评测与参数扫描。

生产路径口径（很重要）：
    `retrieve_from_vector_db` 只把前 N 个 chunk 交给精排（N 由函数默认值决定，当前 20；
    更早的 30 是 Milvus 每路召回数），精排只对这 N 个打分，然后取 top_n、客户端再按阈值过滤。
观测阶段抓的是 30 个 chunk 的全量精排分，所以离线重算必须先截回"生产候选 N"、
再取 top_n、最后套阈值，才能与线上一致。
"""

from __future__ import annotations

import itertools
from typing import Any, Iterable, Sequence

from eval.metrics import (
    bootstrap_ci,
    hit_at_k,
    mrr_at_k,
    ndcg_at_k,
    recall_at_k,
    to_doc_ranking,
)
from eval.paths import normalize_text

K_VALUES = (1, 3, 5, 10, 20, 30)
# 与生产 `rag_component/pipeline.py::retrieve_from_vector_db` 的 limit 默认值保持一致；
# runner 会用 effective_config 里的实际值覆盖，避免代码/评测口径漂移
PRODUCTION_CANDIDATES = 20
OBS_LIMIT = 30


def _dedupe_docs(rows: Iterable[dict[str, Any]]) -> list[str]:
    seen: set[str] = set()
    docs: list[str] = []
    for row in rows:
        doc_id = row.get("doc_id")
        if doc_id and doc_id not in seen:
            seen.add(doc_id)
            docs.append(doc_id)
    return docs


def evaluate_one(
    observation: dict[str, Any],
    query_row: dict[str, Any],
    *,
    top_n: int,
    threshold: float,
    production_candidates: int = PRODUCTION_CANDIDATES,
) -> dict[str, Any]:
    relevant = set(query_row.get("relevant_doc_ids") or [])
    answerable = bool(relevant)
    # 多轮追问的原始问题本身有指代（"那它多少钱"），检索层不做改写，因此不参与检索指标；
    # 追问的效果由生成层的 standalone_query 与路由指标体现。
    retrieval_eligible = answerable and query_row.get("category") not in ("follow_up",)

    base: dict[str, Any] = {
        "qid": query_row["qid"],
        "category": query_row.get("category"),
        "split": query_row.get("split"),
        "query": query_row["query"],
        "answerable": answerable,
        "retrieval_eligible": retrieval_eligible,
        # holdout 泄漏标记：该"无答案题"的答案其实在其他题目的语料里，拒答指标要排除
        "holdout_leak": bool(query_row.get("holdout_leak")),
        "relevant_doc_ids": sorted(relevant),
        "error": observation.get("error"),
        "retrieval": {},
        "production": {},
        "context": {},
        "rerank_top": [],
        "retrieved_docs": [],
    }
    if base["error"]:
        return base

    retrieved = observation.get("retrieved") or []
    rerank = observation.get("rerank") or []

    # 答案片段（chunk 级）：别名出现在哪个 chunk 里，这个 chunk 才是"可用的上下文"
    needles = [
        normalize_text(alias)
        for alias in (query_row.get("answer_aliases") or [])
        if len(normalize_text(alias)) >= 3
    ]
    answer_chunk_ids = [
        chunk["chunk_id"]
        for chunk in retrieved
        if chunk.get("chunk_id") and any(needle in normalize_text(chunk.get("text") or "") for needle in needles)
    ]

    ranking = to_doc_ranking(retrieved)
    base["retrieved_docs"] = ranking[:10]
    base["answer_chunk_ids"] = answer_chunk_ids[:5]

    if answerable:
        for k in K_VALUES:
            base["retrieval"][f"hit@{k}"] = hit_at_k(ranking, relevant, k)
            base["retrieval"][f"recall@{k}"] = recall_at_k(ranking, relevant, k)
        base["retrieval"]["mrr@10"] = mrr_at_k(ranking, relevant, 10)
        base["retrieval"]["ndcg@5"] = ndcg_at_k(ranking, relevant, 5)
        base["retrieval"]["ndcg@10"] = ndcg_at_k(ranking, relevant, 10)
        base["retrieval"]["ndcg@30"] = ndcg_at_k(ranking, relevant, 30)
        base["retrieval"]["recall@30"] = recall_at_k(ranking, relevant, 30)

    # ---- 生产等效：前 production_candidates 个 chunk 参与精排 → 取 top_n → 阈值过滤 ----
    prod_chunk_ids = {
        row.get("chunk_id") for row in retrieved[:production_candidates] if row.get("chunk_id")
    }
    prod_rerank = [row for row in rerank if row.get("chunk_id") in prod_chunk_ids]
    prod_top = prod_rerank[:top_n]
    top_n_docs = _dedupe_docs(prod_top)
    kept = [row for row in prod_top if float(row.get("score") or 0.0) >= threshold]
    kept_docs = _dedupe_docs(kept)
    kept_ids = [row.get("chunk_id") for row in kept if row.get("chunk_id")]
    top_n_ids = [row.get("chunk_id") for row in prod_top if row.get("chunk_id")]
    candidate_ids = [row.get("chunk_id") for row in retrieved[:production_candidates] if row.get("chunk_id")]
    retrieved_ids = [row.get("chunk_id") for row in retrieved if row.get("chunk_id")]

    prod_ranking = to_doc_ranking(retrieved[:production_candidates])
    base["production"] = {
        "candidate_docs": prod_ranking,
        "candidates": len(prod_chunk_ids),
        "top_n": top_n,
        "threshold": threshold,
        "top_n_docs": top_n_docs,
        "kept_chunks": len(kept),
        "kept_docs": kept_docs,
        "top_n_chunk_ids": top_n_ids,
        "kept_chunk_ids": kept_ids,
        "avg_score": (
            round(sum(float(row.get("score") or 0.0) for row in kept) / len(kept), 4) if kept else None
        ),
    }
    answer_chunk_set = set(answer_chunk_ids)
    chunk_flags = {
        "answer_chunk_retrieved": bool(answer_chunk_set & set(retrieved_ids)),
        "answer_chunk_in_candidates": bool(answer_chunk_set & set(candidate_ids)),
        "answer_chunk_kept": bool(answer_chunk_set & set(kept_ids)),
    }
    if answerable:
        base["production"]["recall@candidates"] = recall_at_k(prod_ranking, relevant, len(prod_ranking))
        base["context"] = {
            "hit": bool(set(kept_docs) & relevant),
            "empty": len(kept_docs) == 0,
            "kept_docs": len(kept_docs),
            "has_answer_chunk": bool(answer_chunk_set),
            **chunk_flags,
        }
    else:
        base["context"] = {
            "hit": None,
            "empty": len(kept_docs) == 0,
            "kept_docs": len(kept_docs),
            "has_answer_chunk": bool(answer_chunk_set),
            **chunk_flags,
        }

    # 只保留文档级精排分（去重），badcase 分析要看 gold 是被打低分还是被阈值杀了
    doc_scores: dict[str, float] = {}
    for row in rerank:
        doc_id = row.get("doc_id")
        if doc_id and doc_id not in doc_scores:
            doc_scores[doc_id] = float(row.get("score") or 0.0)
    base["rerank_top"] = [
        {"doc_id": doc_id, "score": round(score, 4), "relevant": doc_id in relevant}
        for doc_id, score in sorted(doc_scores.items(), key=lambda item: item[1], reverse=True)[:15]
    ]
    return base


def evaluate_layer(
    all_queries: Sequence[dict[str, Any]],
    observations: dict[str, dict[str, Any]],
    wanted_qids: Sequence[str],
    *,
    top_n: int,
    threshold: float,
    production_candidates: int = PRODUCTION_CANDIDATES,
) -> list[dict[str, Any]]:
    by_qid = {row["qid"]: row for row in all_queries}
    rows: list[dict[str, Any]] = []
    for qid in wanted_qids:
        query_row = by_qid.get(qid)
        observation = observations.get(qid)
        if query_row is None or observation is None:
            continue
        rows.append(
            evaluate_one(
                observation,
                query_row,
                top_n=top_n,
                threshold=threshold,
                production_candidates=production_candidates,
            )
        )
    return rows


def _mean(values: Iterable[float | int | None]) -> float | None:
    numbers = [float(value) for value in values if value is not None]
    return sum(numbers) / len(numbers) if numbers else None


def aggregate(
    rows: Sequence[dict[str, Any]],
    *,
    top_n: int,
    threshold: float,
    production_candidates: int = PRODUCTION_CANDIDATES,
) -> dict[str, Any]:
    ok = [row for row in rows if not row.get("error")]
    answerable_all = [row for row in ok if row["answerable"]]
    # 追问题的原始 query 有指代，检索层不做改写，不参与检索/上下文指标
    answerable = [row for row in answerable_all if row.get("retrieval_eligible")]
    excluded = [row for row in answerable_all if not row.get("retrieval_eligible")]
    # 检索层拒答只统计"业务上确实无答案"的题；chitchat/injection 不走检索，不能算进来
    unanswerable_all = [row for row in ok if row["category"] == "unanswerable"]
    # holdout 泄漏题（答案其实在语料里）从拒答分母剔除，另报原始口径
    unanswerable = [row for row in unanswerable_all if not row.get("holdout_leak")]
    leaked = [row for row in unanswerable_all if row.get("holdout_leak")]

    retrieval: dict[str, float | None] = {}
    for k in K_VALUES:
        retrieval[f"hit@{k}"] = _mean(row["retrieval"].get(f"hit@{k}") for row in answerable)
        retrieval[f"recall@{k}"] = _mean(row["retrieval"].get(f"recall@{k}") for row in answerable)
    for metric in ("mrr@10", "ndcg@5", "ndcg@10", "ndcg@30"):
        retrieval[metric] = _mean(row["retrieval"].get(metric) for row in answerable)
    retrieval["recall@candidates"] = _mean(
        row["production"].get("recall@candidates") for row in answerable
    )

    context_hit = _mean(row["context"].get("hit") for row in answerable)
    answer_chunk_hit = _mean(row["context"].get("answer_chunk_kept") for row in answerable)
    answer_chunk_candidates = _mean(
        row["context"].get("answer_chunk_in_candidates") for row in answerable
    )
    answer_chunk_retrieved = _mean(row["context"].get("answer_chunk_retrieved") for row in answerable)
    empty_rate_answerable = _mean(1 if row["context"].get("empty") else 0 for row in answerable)
    refusal_rate = _mean(1 if row["context"].get("empty") else 0 for row in unanswerable)
    refusal_rate_raw = _mean(1 if row["context"].get("empty") else 0 for row in unanswerable_all)
    avg_kept = _mean(row["context"].get("kept_docs") for row in answerable)
    avg_kept_unanswerable = _mean(row["context"].get("kept_docs") for row in unanswerable)

    ci: dict[str, list[float | None]] = {}
    for metric in ("hit@5", "recall@10", "mrr@10", "ndcg@10"):
        values = [row["retrieval"].get(metric) for row in answerable]
        integers = [float(value) for value in values if value is not None]
        ci[f"retrieval.{metric}"] = list(bootstrap_ci(integers))
    ci["context.hit"] = list(
        bootstrap_ci([1.0 if row["context"].get("hit") else 0.0 for row in answerable])
    )
    ci["context.answer_chunk_hit"] = list(
        bootstrap_ci([1.0 if row["context"].get("answer_chunk_kept") else 0.0 for row in answerable])
    )
    ci["refusal.retrieval_refusal_rate"] = list(
        bootstrap_ci([1.0 if row["context"].get("empty") else 0.0 for row in unanswerable])
    )

    return {
        "config": {
            "top_n": top_n,
            "threshold": threshold,
            "production_candidates": production_candidates,
            "observation_limit": max(OBS_LIMIT, production_candidates),
        },
        "counts": {
            "total": len(rows),
            "ok": len(ok),
            "errors": len(rows) - len(ok),
            "answerable": len(answerable),
            "unanswerable": len(unanswerable),
            "unanswerable_total": len(unanswerable_all),
            "unanswerable_leaked": len(leaked),
            "excluded_follow_up": len(excluded),
        },
        "retrieval": retrieval,
        "context": {
            "hit": context_hit,
            "answer_chunk_hit": answer_chunk_hit,
            "answer_chunk_in_candidates": answer_chunk_candidates,
            "answer_chunk_retrieved": answer_chunk_retrieved,
            "empty_rate_answerable": empty_rate_answerable,
            "avg_kept_docs": avg_kept,
            "avg_kept_docs_unanswerable": avg_kept_unanswerable,
        },
        "refusal": {
            "retrieval_refusal_rate": refusal_rate,
            "retrieval_refusal_rate_raw": refusal_rate_raw,
            "false_refusal_rate": empty_rate_answerable,
        },
        "ci": ci,
    }


def classify_failure(row: dict[str, Any]) -> str | None:
    """给 badcase 分型：失败原因直接决定优化建议指向哪个环节。

    以"答案片段（chunk 级）是否进入最终上下文"为准——文档级命中但答案 chunk 没进上下文，
    对生成层来说依然是无用上下文。
    """
    if row.get("error"):
        return "调用失败"
    if not row["answerable"] or not row.get("retrieval_eligible"):
        return None
    context = row.get("context") or {}
    if context.get("answer_chunk_kept"):
        return None
    answer_chunk_ids = set(row.get("answer_chunk_ids") or [])
    if not answer_chunk_ids:
        return "答案片段缺失（别名在 top-30 chunk 里都找不到）"
    if not context.get("answer_chunk_retrieved"):
        return "未召回（答案片段不在 top-30）"
    if not context.get("answer_chunk_in_candidates"):
        return "候选截断（答案片段没进生产候选）"
    production = row.get("production") or {}
    if not (answer_chunk_ids & set(production.get("top_n_chunk_ids") or [])):
        return "top_n 截断（答案片段在候选内，但精排前 top_n 没轮到）"
    if not (answer_chunk_ids & set(production.get("kept_chunk_ids") or [])):
        return "阈值误杀（答案片段进了 top_n，但精排分低于阈值）"
    return "其他（需人工看明细）"


# ---------- 扫描 ----------

def sweep_table(
    all_queries: Sequence[dict[str, Any]],
    observations: dict[str, dict[str, Any]],
    wanted_qids: Sequence[str],
    *,
    top_n_values: Sequence[int],
    thresholds: Sequence[float],
    candidate_values: Sequence[int] = (PRODUCTION_CANDIDATES,),
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for candidates, top_n, threshold in itertools.product(
        candidate_values, top_n_values, thresholds
    ):
        per_query = evaluate_layer(
            all_queries,
            observations,
            wanted_qids,
            top_n=top_n,
            threshold=threshold,
            production_candidates=candidates,
        )
        agg = aggregate(per_query, top_n=top_n, threshold=threshold)
        rows.append(
            {
                "candidates": candidates,
                "top_n": top_n,
                "threshold": threshold,
                "n": agg["counts"]["ok"],
                "answerable": agg["counts"]["answerable"],
                "unanswerable": agg["counts"]["unanswerable"],
                "hit@5": agg["retrieval"].get("hit@5"),
                "recall@10": agg["retrieval"].get("recall@10"),
                "mrr@10": agg["retrieval"].get("mrr@10"),
                "ndcg@10": agg["retrieval"].get("ndcg@10"),
                "context_hit": agg["context"].get("answer_chunk_hit"),
                "context_hit_doc": agg["context"].get("hit"),
                "false_refusal": agg["context"].get("empty_rate_answerable"),
                "retrieval_refusal": agg["refusal"].get("retrieval_refusal_rate"),
                "avg_kept_docs": agg["context"].get("avg_kept_docs"),
            }
        )
    _mark_pareto(rows)
    return rows


def _mark_pareto(rows: list[dict[str, Any]]) -> None:
    """Pareto 前沿：context_hit / retrieval_refusal 越大越好，avg_kept_docs 越小越好。"""
    for row in rows:
        row["pareto"] = True
        for other in rows:
            if other is row:
                continue
            no_worse = (
                (other["context_hit"] or 0) >= (row["context_hit"] or 0)
                and (other["retrieval_refusal"] or 0) >= (row["retrieval_refusal"] or 0)
                and (other["avg_kept_docs"] or 0) <= (row["avg_kept_docs"] or 0)
            )
            strictly_better = (
                (other["context_hit"] or 0) > (row["context_hit"] or 0)
                or (other["retrieval_refusal"] or 0) > (row["retrieval_refusal"] or 0)
                or (other["avg_kept_docs"] or 0) < (row["avg_kept_docs"] or 0)
            )
            if no_worse and strictly_better:
                row["pareto"] = False
                break


def format_sweep_markdown(rows: Sequence[dict[str, Any]], *, suite: str, split: str) -> str:
    lines = [
        f"# 候选数 × top_n × 阈值扫描（{suite} / {split}）",
        "",
        "> 诊断用途：只重算离线观测，未修改 `.env`、未应用任何优化。",
        "> `candidates` = 生产检索交给精排的 chunk 数（当前代码硬编码为 10）；调大它需要改代码，",
        "> 所以这里仅用于量化“如果改大能提升多少”。",
        "",
        "| 候选数 | top_n | 阈值 | 答案片段命中 | 误拒率 | 该拒未拒率 | 平均保留文档 | hit@5 | MRR@10 | Pareto |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        lines.append(
            "| {c} | {top_n} | {threshold} | {ch} | {fr} | {rr} | {kept} | {hit5} | {mrr} | {pareto} |".format(
                c=row.get("candidates", 10),
                top_n=row["top_n"],
                threshold=row["threshold"],
                ch=f"{(row['context_hit'] or 0) * 100:.1f}%",
                fr=f"{(row['false_refusal'] or 0) * 100:.1f}%",
                rr="n/a" if row["retrieval_refusal"] is None else f"{row['retrieval_refusal'] * 100:.1f}%",
                kept="n/a" if row["avg_kept_docs"] is None else f"{row['avg_kept_docs']:.2f}",
                hit5="n/a" if row["hit@5"] is None else f"{row['hit@5'] * 100:.1f}%",
                mrr="n/a" if row["mrr@10"] is None else f"{row['mrr@10']:.3f}",
                pareto="✅" if row.get("pareto") else "",
            )
        )
    return "\n".join(lines) + "\n"


async def sweep_cli(args) -> int:
    from datetime import datetime
    from pathlib import Path

    from eval.config import apply_overrides, effective_config, ensure_eval_backend, load_suite
    from eval.observations import RERANK_POOL, collect_observations
    from eval.paths import RUNS_DIR, make_run_id, read_jsonl, write_json, write_jsonl
    from eval.runner import filter_queries  # 复用同一套 split 口径

    suite_cfg = load_suite(args.suite)
    apply_overrides(milvus_db=suite_cfg["milvus_db"], collection=suite_cfg["collection"])
    await ensure_eval_backend()
    all_queries = read_jsonl(Path(suite_cfg["queries"]))
    split = args.split or ("dev" if args.suite == "rgb_zh" else "test")
    wanted = filter_queries(all_queries, split)
    if not wanted:
        raise SystemExit(f"split={split} 没有题目")

    top_n_values = (
        [int(value) for value in args.top_n.split(",")] if args.top_n else [5, 8]
    )
    thresholds = (
        [float(value) for value in args.thresholds.split(",")]
        if args.thresholds
        else [0.1, 0.2]
    )
    candidates = (
        [int(value) for value in args.candidates.split(",")]
        if getattr(args, "candidates", None)
        else [10, 20, 30]
    )
    # 观测池/精排池至少覆盖要扫描的最大候选数，否则扫描结果会被观测上限截断
    observations, cache_key = await collect_observations(
        suite_cfg,
        all_queries,
        wanted=wanted,
        limit=max(OBS_LIMIT, max(candidates)),
        rerank_pool=max(RERANK_POOL, max(candidates)),
        concurrency=4,
    )
    rows = sweep_table(
        all_queries,
        observations,
        [row["qid"] for row in wanted],
        top_n_values=top_n_values,
        thresholds=thresholds,
        candidate_values=candidates,
    )

    run_id = make_run_id(args.suite, args.label)
    run_dir = RUNS_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    write_json(run_dir / "meta.json", {
        "run_id": run_id,
        "kind": "sweep",
        "suite": args.suite,
        "label": args.label,
        "split": split,
        "n": len(wanted),
        "cache_key": cache_key,
        "started_at": datetime.now().isoformat(timespec="seconds"),
        "effective_config": effective_config(),
        "note": "扫参只重算观测缓存，未修改 .env / 未改代码",
    })
    write_jsonl(run_dir / "sweep.jsonl", rows)
    (run_dir / "sweep.md").write_text(
        format_sweep_markdown(rows, suite=args.suite, split=split), encoding="utf-8"
    )
    current = effective_config()
    print(
        f"扫描完成：{len(rows)} 组（当前生产配置 top_n={current['top_n']}、"
        f"阈值={current['score_threshold']}、候选={current.get('production_rerank_candidates')}）"
    )
    print(f"结果：{run_dir / 'sweep.md'}")
    return 0
