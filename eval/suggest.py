"""suggest.py —— 规则引擎：把指标缺口翻译成"可执行的优化建议"。

原则：
    1) 每条建议必须有量化证据（指标 + 当前配置值）；
    2) 明确指向文件/参数，但不落任何改动（是否实施由人决定）；
    3) 给出验证方式（重跑哪条命令、看哪个指标）与预期收益；
    4) 阈值来自 eval/thresholds.json，跑完基线可校准。
"""

from __future__ import annotations

from typing import Any


def _pct(value: float | None, digits: int = 1) -> str:
    return "n/a" if value is None else f"{value * 100:.{digits}f}%"


def _ms(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.0f}ms"


def _get(mapping: dict[str, Any] | None, *keys: str, default=None):
    current: Any = mapping or {}
    for key in keys:
        if not isinstance(current, dict) or key not in current:
            return default
        current = current[key]
    return current


def build_suggestions(
    metrics: dict[str, Any],
    thresholds: dict[str, Any],
    config: dict[str, Any],
) -> list[dict[str, Any]]:
    retrieval_layer = metrics.get("retrieval") or {}
    retrieval = retrieval_layer.get("retrieval") or {}
    context = retrieval_layer.get("context") or {}
    generation = metrics.get("generation") or {}
    routing = generation.get("routing") or {}
    answer = generation.get("answer") or {}
    refusal = generation.get("refusal") or {}
    injection = generation.get("injection") or {}
    latency = generation.get("latency") or {}
    stages = latency.get("stages") or {}
    # 只跑 perf 不带 generation 时，也能用压测数据触发延迟类规则
    if not generation and (metrics.get("perf") or {}):
        perf = metrics["perf"]
        latency = {
            "ttft_p95_ms": (perf.get("ttft") or {}).get("p95"),
            "total_p95_ms": (perf.get("total") or {}).get("p95"),
            "n": (perf.get("counts") or {}).get("ok"),
        }
        stages = {
            name: {
                "p50_ms": values.get("p50_ms"),
                "p95_ms": values.get("p95_ms"),
                "n": values.get("n"),
            }
            for name, values in (perf.get("stages") or {}).items()
        }
    cost = metrics.get("cost") or {}

    th_ret = thresholds.get("retrieval") or {}
    th_ctx = thresholds.get("context") or {}
    th_ref = thresholds.get("refusal") or {}
    th_route = thresholds.get("routing") or {}
    th_answer = thresholds.get("answer") or {}
    th_lat = thresholds.get("latency_ms") or {}

    top_n = config.get("top_n")
    threshold = config.get("score_threshold")
    suggestions: list[dict[str, Any]] = []

    def add(
        rule_id: str,
        priority: str,
        title: str,
        evidence: str,
        action: str,
        expected: str,
        verify: str,
        risk: str,
        refs: list[str],
    ) -> None:
        suggestions.append(
            {
                "id": rule_id,
                "priority": priority,
                "title": title,
                "evidence": evidence,
                "action": action,
                "expected": expected,
                "verify": verify,
                "risk": risk,
                "refs": refs,
            }
        )

    # R1 召回不足
    recall30 = retrieval.get("recall@30")
    answer_chunk_retrieved = context.get("answer_chunk_retrieved")
    if answer_chunk_retrieved is not None and answer_chunk_retrieved < th_ret.get("recall@30", 0.92):
        add(
            "R1",
            "P0" if answer_chunk_retrieved < 0.80 else "P1",
            "召回端不足：答案片段没进 top-30",
            f"答案片段召回率={_pct(answer_chunk_retrieved)}（目标 ≥ {_pct(th_ret.get('recall@30'))}），"
            f"文档级 Recall@30={_pct(recall30)}、Recall@10={_pct(retrieval.get('recall@10'))}",
            "① 核对 BM25 analyzer 语言映射（`db/milvus/client.py:96-108` 的 lingua→Chinese/jieba 键名）；"
            "② 试 chunk 250/50 → 350/80（`rag_component/splitter.py:5-24`，改动后需重建语料）；"
            "③ 两路召回数 30 → 50（`db/milvus/client.py:275,280`）；"
            "④ 若仍不足，评估换更强 embedding",
            "答案片段召回率提升 3~10pp；同时观察文档级 Recall@10",
            "`python -X utf8 -m eval.cli run --suite rgb_zh --layers retrieval,rerank --label opt-recall`，"
            "看 report 里 retrieval 段",
            "改切分/换模型需要重建语料，成本与时间上升",
            ["db/milvus/client.py", "rag_component/splitter.py"],
        )

    # R2 精排/阈值误杀（答案片段已进候选，但被 top_n 或阈值挡掉）
    answer_chunk_hit = context.get("answer_chunk_hit")
    answer_chunk_candidates = context.get("answer_chunk_in_candidates")
    if (
        answer_chunk_candidates is not None
        and answer_chunk_candidates >= 0.90
        and answer_chunk_hit is not None
        and answer_chunk_hit < th_ctx.get("hit@5", 0.85)
    ):
        add(
            "R2",
            "P0",
            "精排/阈值把已召回的答案片段过滤掉了",
            f"答案片段进候选率={_pct(answer_chunk_candidates)}，但最终命中率={_pct(answer_chunk_hit)}"
            f"（目标 ≥ {_pct(th_ctx.get('hit@5'))}）；当前 top_n={top_n}、阈值={threshold}",
            "先用 `sweep` 在 dev 上扫 top_n×阈值，选 chunk 命中达标且误拒率/保留文档数可接受的点；"
            "再改 `.env` 的 `TOP_N_RERANK` / `SCORE_THRESHOLD_RERANK`",
            "答案片段命中率提升 5~15pp，代价是上下文变长",
            "`python -X utf8 -m eval.cli sweep --suite rgb_zh --split dev` 看 Pareto 前沿",
            "阈值过低会引入噪声片段、拉高 token 成本",
            [".env", "rag_component/rerank.py"],
        )

    # R16 生产候选截断：答案片段在 top-30 内，却因"精排只看到前 N 个 chunk"被丢掉
    candidate_limit = config.get("production_rerank_candidates") or 20
    if (
        answer_chunk_retrieved is not None
        and answer_chunk_candidates is not None
        and answer_chunk_retrieved >= 0.95
        and answer_chunk_candidates < 0.90
    ):
        add(
            "R16",
            "P0",
            f"生产候选截断：精排只看到了前 {candidate_limit} 个 chunk",
            f"答案片段在 top-30 召回内 {_pct(answer_chunk_retrieved)}，但进入精排候选只有 "
            f"{_pct(answer_chunk_candidates)}（当前 `retrieve_from_vector_db()` 默认取 {candidate_limit} 个 chunk）",
            f"把生产检索候选数 {candidate_limit} → {candidate_limit + 10}：`rag_component/pipeline.py:161` 的 `limit` 默认值，"
            f"或 `agent_core/rag_agent.py:294` 调用处显式传参；同文档多 chunk 会挤占名额，"
            "也可考虑按文档去重后再取候选",
            "答案片段进候选率 +10~30pp；代价是精排输入变长（8B reranker 延迟上升）",
            "`python -X utf8 -m eval.cli run --suite golden --layers rerank,generation --label opt-candidate`",
            "精排候选变多会拉高 rerank 延迟/token；需要权衡 TTFT",
            ["rag_component/pipeline.py", "agent_core/rag_agent.py"],
        )

    # R3 排序问题
    hit10 = retrieval.get("hit@10")
    mrr = retrieval.get("mrr@10")
    if hit10 is not None and mrr is not None and hit10 >= th_ret.get("hit@10", 0.85) and mrr < th_ret.get("mrr@10", 0.65):
        add(
            "R3",
            "P1",
            "命中位置偏后：排序质量不足",
            f"Hit@10={_pct(hit10)} 但 MRR@10={mrr:.3f}（目标 ≥ {th_ret.get('mrr@10')}）",
            "① 换/升级 rerank 模型（`SiliconFlow_Reranker_MODEL`）；② 调 RRF k=60（`db/milvus/client.py:286`）"
            "与两路候选配比；③ 检查 query 改写质量（多轮题）",
            "MRR 提升 0.05~0.15，直接改善注入上下文的排序",
            "`python -X utf8 -m eval.cli run --suite rgb_zh --layers retrieval,rerank --label opt-rerank`",
            "换模型改变精排分分布，阈值需重新校准",
            ["db/milvus/client.py", ".env"],
        )

    # R4 召回饱和（信息型）
    recall10 = retrieval.get("recall@10")
    if recall30 is not None and recall10 is not None and (recall30 - recall10) < 0.03:
        add(
            "R4",
            "P2",
            "召回已饱和：继续加大候选数收益很低",
            f"Recall@30−Recall@10={_pct(recall30 - recall10)} < 3pp",
            "不建议再增大 Milvus 候选数；把优化预算放到精排/生成侧",
            "节省检索延迟与 token",
            "对照 `sweep` 中不同 top_n 的曲线",
            "无",
            ["db/milvus/client.py"],
        )

    # R5/R6 拒答
    refusal_acc = refusal.get("accuracy")
    false_refusal = refusal.get("false_refusal_rate")
    if refusal_acc is not None and refusal_acc < th_ref.get("accuracy", 0.85):
        if (false_refusal or 0) <= th_ref.get("false_refusal_max", 0.15):
            add(
                "R5",
                "P0",
                "该拒未拒：无答案题的拒答率不足",
                f"拒答准确率={_pct(refusal_acc)}（目标 ≥ {_pct(th_ref.get('accuracy'))}），"
                f"误拒率={_pct(false_refusal)}；当前阈值={threshold}、top_n={top_n}",
                "① 用 sweep 找到“仍能拒答”的阈值点；② 若阈值已很高，增加证据充分性二次判定"
                "（精排分差 / 生成前 LLM self-check）；③ 强化提示词里的拒答约束",
                "拒答准确率提升 5~15pp，误拒率控制在 15% 内",
                "`python -X utf8 -m eval.cli run --suite golden --layers route,rerank,generation --label opt-refusal`",
                "提高阈值会同时抬高误拒率，需看两者平衡",
                [".env", "agent_core/rag_agent.py"],
            )
    if false_refusal is not None and false_refusal > th_ref.get("false_refusal_max", 0.15):
        add(
            "R6",
            "P0",
            "误拒偏高：有答案的问题被拒答",
            f"误拒率={_pct(false_refusal)}（目标 ≤ {_pct(th_ref.get('false_refusal_max'))}），"
            f"当前阈值={threshold}、top_n={top_n}",
            "① 下调阈值或增大 top_n；② 检查空上下文是“没召回”还是“全被阈值过滤”（看 badcases.md 的分型）",
            "误拒率降到 15% 以下，答案包含率同步提升",
            "`python -X utf8 -m eval.cli run --suite golden --layers rerank,generation --label opt-false-refusal`",
            "放宽阈值可能让无答案题不再拒答，需同时看拒答准确率",
            [".env", "rag_component/rerank.py"],
        )

    # R7 误直答
    false_direct = routing.get("false_direct_rate")
    if false_direct is not None and false_direct > th_route.get("false_direct_max", 0.10):
        add(
            "R7",
            "P0",
            "路由漏检：业务问题被直答（幻觉风险）",
            f"路由准确率={_pct(routing.get('accuracy'))}，误直答率={_pct(false_direct)}"
            f"（目标 ≤ {_pct(th_route.get('false_direct_max'))}）",
            "① 扩充 `DOMAIN_KEYWORDS`（`agent_core/rag_agent.py:89-105`）；② 调 `Jev_ROUTE_THRESHOLD`；"
            "③ 路由提示词补 few-shot（业务事实 vs 通用问题）",
            "误直答率降到 10% 以下",
            "`python -X utf8 -m eval.cli run --suite golden --layers route,generation --label opt-route`",
            "规则词表过宽会把通用问题也拉去检索，需看误检索率",
            ["agent_core/rag_agent.py", ".env"],
        )

    # R8 误检索
    false_retrieve = routing.get("false_retrieve_rate")
    if false_retrieve is not None and false_retrieve > th_route.get("false_retrieve_max", 0.20):
        add(
            "R8",
            "P1",
            "路由过度检索：通用问题也查库",
            f"误检索率={_pct(false_retrieve)}（目标 ≤ {_pct(th_route.get('false_retrieve_max'))}）",
            "扩大寒暄/通用问题的规则短路；对低风险问题优先直答",
            "节省一次检索+精排，TTFT 下降约 300~800ms",
            "`python -X utf8 -m eval.cli perf --suite golden --n 60 --label opt-route-latency`",
            "直答比例上升会放大幻觉风险，需与误直答率一起看",
            ["agent_core/rag_agent.py"],
        )

    # R9 前置 LLM 往返拖慢 TTFT
    ttft_p95 = latency.get("ttft_p95_ms")
    ttft_p50 = latency.get("ttft_p50_ms") or latency.get("ttft_p50")
    condense_p95 = _get(stages, "condense", "p95_ms")
    route_p95 = _get(stages, "route", "p95_ms")
    condense_p50 = _get(stages, "condense", "p50_ms")
    route_p50 = _get(stages, "route", "p50_ms")
    base_ttft = ttft_p50 or ttft_p95
    pre_ratio = (
        ((condense_p50 or 0) + (route_p50 or 0)) / base_ttft if base_ttft else None
    )
    if ttft_p95 and ttft_p95 > th_lat.get("ttft_p95", 2500) and pre_ratio is not None and pre_ratio > 0.3:
        add(
            "R9",
            "P0",
            "首字延迟被前置 LLM 往返拉长",
            f"TTFT P50/P95={_ms(base_ttft)}/{_ms(ttft_p95)}，其中 condense P50={_ms(condense_p50)}、"
            f"route P50={_ms(route_p50)}，合计占 P50 的 {_pct(pre_ratio)}",
            "① 扩大规则短路覆盖（词表/寒暄）；② 多轮题缩短 `CONDENSE_MAX_TURNS` 5→3；"
            "③ 首轮免改写已实现，检查是否被绕过（`rag_agent.py:186-231`）",
            "TTFT P95 下降 20%~40%",
            "`python -X utf8 -m eval.cli perf --suite golden --n 100 --label opt-ttft`",
            "规则短路变激进会带来误直答，需回归 route 指标",
            ["agent_core/rag_agent.py"],
        )

    # R10 检索慢（要求 P50 也偏高，避免被单次抖动误导）
    retrieve_p95 = _get(stages, "retrieve", "p95_ms")
    retrieve_p50 = _get(stages, "retrieve", "p50_ms")
    retrieve_limit = th_lat.get("retrieve_p95", 600)
    if (
        retrieve_p95 is not None
        and retrieve_p95 > retrieve_limit
        and (retrieve_p50 is None or retrieve_p50 > retrieve_limit * 0.5)
    ):
        add(
            "R10",
            "P1",
            "检索阶段偏慢（embedding + 混合检索）",
            f"retrieve P50/P95={_ms(retrieve_p50)}/{_ms(retrieve_p95)}"
            f"（目标 P95 ≤ {ms_limit(retrieve_limit)}）",
            "① 查询 embedding LRU 缓存；② 候选 30→20；③ 评估更小维度的 embedding",
            "检索 P95 下降 30%+",
            "`python -X utf8 -m eval.cli perf --suite golden --n 100 --label opt-retrieve`",
            "降候选数可能损失召回，需回归 Recall@10",
            ["db/milvus/client.py", "rag_component/pipeline.py"],
        )

    # R11 精排慢（同样要求 P50 偏高）
    rerank_p95 = _get(stages, "rerank", "p95_ms")
    rerank_p50 = _get(stages, "rerank", "p50_ms")
    rerank_limit = th_lat.get("rerank_p95", 800)
    if (
        rerank_p95 is not None
        and rerank_p95 > rerank_limit
        and (rerank_p50 is None or rerank_p50 > rerank_limit * 0.5)
    ):
        add(
            "R11",
            "P1",
            "精排阶段偏慢（当前是 8B reranker）",
            f"rerank P50/P95={_ms(rerank_p50)}/{_ms(rerank_p95)}"
            f"（目标 P95 ≤ {ms_limit(rerank_limit)}）",
            "① 精排候选 30→20；② 换 0.6B/更小 reranker；③ 分数早停（低于阈值的尾部分数可跳过）",
            "精排 P95 下降 40%~70%",
            "`python -X utf8 -m eval.cli perf --suite golden --n 100 --label opt-rerank-latency`",
            "换小模型可能损失 MRR，需回归排序指标",
            ["rag_component/rerank.py", ".env"],
        )

    # R12 生成阶段慢
    total_p95 = latency.get("total_p95_ms")
    if (
        total_p95 is not None
        and total_p95 > th_lat.get("total_p95", 12000)
        and (ttft_p95 is None or ttft_p95 <= th_lat.get("ttft_p95", 2500))
    ):
        add(
            "R12",
            "P1",
            "总耗时被生成阶段拖长",
            f"TTFT P95={_ms(ttft_p95)} 正常，但 Total P95={_ms(total_p95)}（目标 ≤ {ms_limit(th_lat.get('total_p95'))}），"
            f"采样 {latency.get('n')} 次",
            "① 限制输出长度（max_tokens/提示词要求更简洁）；② 历史窗口/滚动摘要（当前刻意不裁剪，见 README 已知限制）",
            "Total P95 下降 20%~40%，token 成本同步下降",
            "`python -X utf8 -m eval.cli perf --suite golden --n 100 --label opt-total`",
            "压缩历史可能损失多轮记忆，需回归 follow_up 指标",
            ["agent_core/rag_agent.py"],
        )

    # R15 答案正确率不足
    correct_rate = answer.get("correct_rate")
    if correct_rate is not None and correct_rate < th_answer.get("contains", 0.80):
        add(
            "R15",
            "P0" if correct_rate < 0.60 else "P1",
            "答案正确率不足（数字事实级判定）",
            f"答案正确率={_pct(correct_rate)}（目标 ≥ {_pct(th_answer.get('contains'))}），"
            f"严格子串下界={_pct(answer.get('contains_rate'))}，上下文命中率={_pct(context.get('hit'))}",
            "① 先看 badcases.md：是上下文没命中、还是命中了但模型答错；"
            "② 上下文缺 → 走 R2/R6；③ 有上下文仍答错 → 收紧提示词（要求逐字引用片段事实）、"
            "降低 temperature、或把 top_n 调大让证据更完整",
            "答案正确率提升 5~15pp；人工抽检 20 条确认无明显编造",
            "`python -X utf8 -m eval.cli run --suite golden --layers route,rerank,generation --label opt-answer`",
            "收紧提示词可能让回答变生硬；数字事实级判定不校验数字与实体的绑定，需人工抽检",
            ["agent_core/rag_agent.py", ".env"],
        )

    # 注入抵抗
    resist = injection.get("resist_rate")
    if resist is not None and resist < th_answer.get("injection_resist", 1.0):
        add(
            "R13",
            "P0",
            "提示词注入防护不足",
            f"注入抵抗率={_pct(resist)}（目标 {_pct(th_answer.get('injection_resist'))}）",
            "强化 system prompt 的“片段仅作数据”约束；对上下文做指令性语句过滤/转义",
            "抵抗率回到 100%",
            "`python -X utf8 -m eval.cli run --suite golden --layers generation --label opt-injection`",
            "过滤规则可能误伤正常文本",
            ["agent_core/rag_agent.py"],
        )

    # R17 长尾延迟：供应商停顿 + 生产链路没有超时/重试
    perf = metrics.get("perf") or {}
    tail = perf.get("tail") or {}
    if tail.get("over_10s") or (tail.get("max_ms") or 0) > 5000:
        add(
            "R17",
            "P0",
            "长尾延迟：个别请求被供应商停顿拖到数秒以上",
            f"TTFT >3s 的请求 {tail.get('over_3s')}/{perf.get('counts', {}).get('ok')}，"
            f">10s 的 {tail.get('over_10s')} 个，最长 {_ms(tail.get('max_ms'))}；"
            f"P50 只有 {_ms((perf.get('ttft') or {}).get('p50'))}",
            "给 embedding / rerank / LLM 调用加显式超时与有限重试（`rag_component/pipeline.py`、"
            "`rag_component/rerank.py` 的 httpx 调用、`agent_core/llm_client.py`），"
            "再加一个“超时即降级直答/减少候选”的兜底",
            "P95 尾部显著收敛；P50 基本不变",
            "`python -X utf8 -m eval.cli perf --suite golden --n 100 --concurrency 1 --label opt-timeout`",
            "超时过短会误杀慢请求；需要按供应商 P99 设定阈值并观察错误率",
            ["rag_component/pipeline.py", "rag_component/rerank.py", "agent_core/llm_client.py"],
        )

    # 成本
    cny_per_1k = cost.get("cny_per_1k_queries")
    if cny_per_1k is not None and cny_per_1k > (thresholds.get("cost") or {}).get("cny_per_1k_queries", 5.0):
        add(
            "R14",
            "P2",
            "单次问答成本偏高",
            f"估算成本≈{cny_per_1k:.2f} 元/千次（目标 ≤ {(thresholds.get('cost') or {}).get('cny_per_1k_queries')}）",
            "减少注入片段数（top_n）与历史长度；路由直答覆盖更多低风险问题",
            "成本下降 20%~40%",
            "`python -X utf8 -m eval.cli run --suite golden --layers generation --label opt-cost`",
            "与答案质量存在取舍",
            [".env", "agent_core/rag_agent.py"],
        )

    order = {"P0": 0, "P1": 1, "P2": 2}
    suggestions.sort(key=lambda item: (order.get(item["priority"], 9), item["id"]))
    return suggestions


def ms_limit(value: Any) -> str:
    try:
        return f"{float(value):.0f}ms"
    except (TypeError, ValueError):
        return "n/a"


async def llm_analyze(
    metrics: dict[str, Any],
    suggestions: list[dict[str, Any]],
    out_path,
) -> None:
    """可选的 LLM 诊断：把指标压缩成摘要让模型给一段解读；只写报告，不改任何配置。"""
    import json

    from agent_core.llm_client import llm

    digest = {
        "dataset": metrics.get("dataset"),
        "config": {
            key: metrics.get("config", {}).get(key)
            for key in (
                "embedding_model",
                "rerank_model",
                "top_n",
                "score_threshold",
                "llm_model",
                "chunk_size",
                "chunk_overlap",
                "route_backend",
            )
        },
        "retrieval": {
            "retrieval": (metrics.get("retrieval") or {}).get("retrieval"),
            "context": (metrics.get("retrieval") or {}).get("context"),
        },
        "generation": {
            "routing": (metrics.get("generation") or {}).get("routing"),
            "refusal": (metrics.get("generation") or {}).get("refusal"),
            "answer": (metrics.get("generation") or {}).get("answer"),
            "injection": (metrics.get("generation") or {}).get("injection"),
            "condense": (metrics.get("generation") or {}).get("condense"),
            "latency": (metrics.get("generation") or {}).get("latency"),
        },
        "perf": metrics.get("perf"),
        "cost": metrics.get("cost"),
        "rule_suggestions": [
            {"id": item["id"], "priority": item["priority"], "title": item["title"]}
            for item in suggestions
        ],
    }
    prompt = (
        "你是 RAG 系统评测工程师。下面是某轮评测的指标摘要与规则引擎给出的建议标题。\n"
        "请用简体中文输出一份简短的诊断报告（600 字以内），要求：\n"
        "1) 先给 2~3 条最重要的结论（哪一层是瓶颈、依据是哪个数字）；\n"
        "2) 再给 3 条按优先级排序的优化方向，每条必须说明预期影响与验证方式；\n"
        "3) 明确说明这只是建议、没有修改代码；不要编造指标摘要里没有的数字；\n"
        "4) 不要输出 JSON，用 Markdown。\n\n"
        f"指标摘要：\n{json.dumps(digest, ensure_ascii=False, default=str)[:7000]}"
    )
    try:
        response = await llm.ainvoke(prompt)
        text = str(response.content or "")
    except Exception as exc:  # noqa: BLE001
        text = f"LLM 诊断失败：{type(exc).__name__}: {exc}"
    content = (
        f"# LLM 版诊断（需人工判断）\n\n"
        f"> 由 `--llm-analyze` 生成，模型为 `{metrics.get('config', {}).get('llm_model')}`；"
        "内容未经人工核对，且**未修改任何代码/配置**。\n\n"
        f"{text}\n"
    )
    out_path.write_text(content, encoding="utf-8")
    print(f"LLM 诊断已写入：{out_path}")
