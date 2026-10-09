"""judge.py —— 评测侧的 LLM-as-judge：**只复核规则判错的样例**，纠正误判。

为什么只复核失败样例：
    规则匹配（严格子串 / 数字事实 / LCS）的已知问题是"答对了但表述不同"会被判错（假阴性）。
    这类样例只占少数，逐题仲裁会浪费成本；因此 judge 只处理 `correct=False` 且不是拒答的回答，
    把"规则失败但语义正确"的样例翻案；规则判对的样例默认不再复核（无法发现假阳性，已知局限）。

默认用独立的第三方模型（Xiaomi）以减少同模型自评偏差，失败时回退 DeepSeek。
只改评测数据，不修改任何生产代码。
"""

from __future__ import annotations

import asyncio
import os
from typing import Any, Sequence

from dotenv import load_dotenv
from pydantic import BaseModel, Field

from eval.async_utils import gather_limited
from eval.metrics import is_refusal

# judge 可能被单独调用（python -m eval.cli judge），这里自己读 .env，不依赖其它模块的导入副作用
load_dotenv(override=True)

JUDGE_PROMPT_VERSION = "v1"
JUDGE_CONCURRENCY = 6


class JudgeVerdict(BaseModel):
    """judge 的结构化输出：只判对错 + 简短理由，避免长篇解释影响稳定性。"""

    correct: bool = Field(
        description="回答是否传达了标准答案的核心事实（同义改写算对；数字/日期不一致算错；拒答算错）"
    )
    confidence: float = Field(ge=0.0, le=1.0, description="对本次判定的把握，0~1")
    reason: str = Field(description="一句话理由，指出回答与标准答案的关键差异或一致点")


class EvidenceVerdict(BaseModel):
    """holdout 泄漏审计：给定语料片段，判断是否足以回答该问题。"""

    answerable: bool = Field(description="这些片段是否包含足以回答问题的信息（只看片段，不使用外部知识）")
    confidence: float = Field(ge=0.0, le=1.0, description="对本次判定的把握，0~1")
    reason: str = Field(description="一句话理由，指出片段里哪句话支持/不支持回答")


def judge_candidates() -> list[dict[str, Any]]:
    """judge 客户端候选：优先独立模型（Xiaomi），再回退 DeepSeek。"""
    candidates: list[dict[str, Any]] = []
    primary_model = os.getenv("JUDGE_MODEL") or os.getenv("Xiaomi_MODEL")
    if primary_model:
        candidates.append(
            {
                "label": "judge-primary",
                "provider": os.getenv("JUDGE_PROVIDER", "openai"),
                "model": primary_model,
                "base_url": os.getenv("JUDGE_BASE_URL") or os.getenv("Xiaomi_BASE_URL"),
                "api_key": os.getenv("JUDGE_API_KEY") or os.getenv("Xiaomi_API_KEY"),
                "extra_body": {},
            }
        )
    deepseek_model = os.getenv("DeepSeek_MODEL")
    if deepseek_model:
        candidates.append(
            {
                "label": "judge-deepseek",
                "provider": "deepseek",
                "model": deepseek_model,
                "base_url": os.getenv("DeepSeek_BASE_URL"),
                "api_key": os.getenv("DeepSeek_API_KEY"),
                # DeepSeek 的结构化输出在 thinking 模式下不可用，这里显式关闭
                "extra_body": {"thinking": {"type": "disabled"}},
            }
        )
    return [item for item in candidates if item.get("model") and item.get("api_key")]


_models: list[dict[str, Any]] | None = None
_structured: dict[str, list[dict[str, Any]]] = {}


def _get_models() -> list[dict[str, Any]]:
    """初始化底层 chat 模型（带主/备候选），只做一次。"""
    global _models
    if _models is not None:
        return _models
    from langchain.chat_models import init_chat_model

    prepared: list[dict[str, Any]] = []
    for candidate in judge_candidates():
        try:
            chat = init_chat_model(
                model=candidate["model"],
                model_provider=candidate["provider"],
                base_url=candidate["base_url"],
                api_key=candidate["api_key"],
                temperature=0.0,
                timeout=float(os.getenv("JUDGE_TIMEOUT_SECONDS", "30")),
                max_retries=int(os.getenv("JUDGE_MAX_RETRIES", "1")),
                **({"extra_body": candidate["extra_body"]} if candidate["extra_body"] else {}),
            )
            prepared.append(
                {"label": candidate["label"], "model": candidate["model"], "chat": chat}
            )
        except Exception as exc:  # noqa: BLE001 —— 某个候选不可用不影响其它候选
            print(f"  [judge] 初始化 {candidate['label']} 失败：{type(exc).__name__}: {exc}")
    _models = prepared
    return prepared


def _get_clients(schema: type[BaseModel] = JudgeVerdict) -> list[dict[str, Any]]:
    """按输出 schema 返回带结构化的客户端候选。"""
    key = schema.__name__
    if key not in _structured:
        _structured[key] = [
            {**item, "structured": item["chat"].with_structured_output(schema, include_raw=True)}
            for item in _get_models()
        ]
    return _structured[key]


def _build_prompt(query: str, case: dict[str, Any], answer: str) -> str:
    aliases = [str(item) for item in (case.get("answer_aliases") or [])]
    gold = case.get("gold_answer") or "；".join(dict.fromkeys(aliases))
    return (
        "你是严格的答案判定员。请根据“标准答案”判断“模型回答”是否正确，只判断语义，不要使用外部知识。\n"
        "判定规则：\n"
        "1) 回答表达了标准答案的核心事实即为正确：同义表述、语序变化、补充说明都算对；\n"
        "2) 数字、日期、金额、比例必须一致（等价写法如 1269万/1,269万 可接受）；\n"
        "3) 回答是“无法回答/信息不足”等拒答，而标准答案存在，则判错；\n"
        "4) 回答明显答非所问、与标准答案矛盾或把关键实体答错，判错；\n"
        "5) 不要因为回答啰嗦、格式不同或没有逐字复述而判错。\n\n"
        f"问题：{query}\n"
        f"标准答案：{gold}\n"
        f"模型回答：{answer[:1500]}"
    )


async def _judge_one(row: dict[str, Any], case: dict[str, Any]) -> dict[str, Any]:
    """调用 judge 模型；主模型失败自动换下一下候选，最终失败写 error。"""
    prompt = _build_prompt(case["query"], case, str(row.get("answer") or ""))
    last_error: str | None = None
    for client in _get_clients():
        try:
            result = await asyncio.wait_for(
                client["structured"].ainvoke(prompt),
                timeout=float(os.getenv("JUDGE_TIMEOUT_SECONDS", "30")) + 5,
            )
            parsed: JudgeVerdict | None = result.get("parsed")
            raw = result.get("raw")
            usage = getattr(raw, "usage_metadata", None) or {}
            if parsed is None:
                raise RuntimeError("judge 未返回结构化结果")
            return {
                "correct": bool(parsed.correct),
                "confidence": float(parsed.confidence),
                "reason": str(parsed.reason)[:300],
                "model": client["model"],
                "prompt_version": JUDGE_PROMPT_VERSION,
                "input_tokens": int(usage.get("input_tokens") or 0),
                "output_tokens": int(usage.get("output_tokens") or 0),
            }
        except Exception as exc:  # noqa: BLE001 —— 换下一个候选
            last_error = f"{type(exc).__name__}: {exc}"
    return {"correct": None, "error": last_error, "model": None, "prompt_version": JUDGE_PROMPT_VERSION}


async def judge_rows(
    rows: list[dict[str, Any]],
    queries: Sequence[dict[str, Any]],
    *,
    concurrency: int = JUDGE_CONCURRENCY,
    refresh: bool = False,
    only_failed: bool = True,
    skip_refusal: bool = True,
) -> dict[str, Any]:
    """只对"规则判错且不是拒答"的回答做 judge 复核；原地写回 row['judge'] / row['correct_judged']。"""
    from eval.metrics import is_refusal

    case_by_qid = {row["qid"]: row for row in queries}
    tasks: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for row in rows:
        case = case_by_qid.get(row.get("qid"))
        if case is None or row.get("error"):
            continue
        if not (case.get("answer_aliases") or case.get("gold_answer")):
            continue  # 无答案题不做正确性判定
        if only_failed and row.get("correct") is not False:
            continue  # 规则判对的默认不复核（成本约束）
        if skip_refusal and is_refusal(str(row.get("answer") or "")):
            continue  # 拒答在"有标准答案"的题上必然是失败，judge 无信息增量
        existing = row.get("judge") or {}
        if existing.get("correct") is not None and not refresh:
            continue
        tasks.append((row, case))

    if not tasks:
        return {"n": 0, "ok": 0, "errors": 0, "input_tokens": 0, "output_tokens": 0, "model": None}

    started = asyncio.get_event_loop().time()
    results = await gather_limited(
        [lambda row=row, case=case: _judge_one(row, case) for row, case in tasks], concurrency
    )
    for (row, _), verdict in zip(tasks, results):
        row["judge"] = verdict
        if verdict.get("correct") is not None:
            row["correct_judged"] = bool(verdict["correct"])
    ok = sum(1 for verdict in results if verdict.get("correct") is not None)
    flipped = sum(1 for verdict in results if verdict.get("correct") is True)
    print(
        f"  judge：复核 {len(results)} 题，翻案 {flipped} 题，失败 {len(results)-ok} 题"
        f"（{asyncio.get_event_loop().time()-started:.1f}s，"
        f"模型 {next((v.get('model') for v in results if v.get('model')), 'n/a')}）"
    )
    return {
        "n": len(results),
        "ok": ok,
        "errors": len(results) - ok,
        "flipped": flipped,
        "input_tokens": sum(int(item.get("input_tokens") or 0) for item in results),
        "output_tokens": sum(int(item.get("output_tokens") or 0) for item in results),
        "model": next((item.get("model") for item in results if item.get("model")), None),
        "prompt_version": JUDGE_PROMPT_VERSION,
    }


def _evidence_prompt(question: str, gold: str, passages: list[str]) -> str:
    blocks = "\n\n".join(f"[片段{i + 1}]\n{text[:900]}" for i, text in enumerate(passages))
    return (
        "你是严格的证据判定员。请**只看下面这些片段**，判断它们是否包含回答该问题所需的信息，"
        "不要使用外部知识。\n"
        "判定规则：\n"
        "1) 片段里能明确读到标准答案（或等价表述）→ answerable=true；\n"
        "2) 片段只是提到相关人物/事件，但没有给出答案 → answerable=false；\n"
        "3) 片段里的数字/日期与标准答案不一致 → answerable=false；\n"
        "4) 不要因为片段没有逐字复述标准答案就判 false，同义表述算 true。\n\n"
        f"问题：{question}\n"
        f"标准答案：{gold}\n\n{blocks}"
    )


async def _judge_evidence_one(candidate: dict[str, Any]) -> dict[str, Any]:
    """judge 一个 holdout 候选：语料片段是否足以回答问题。"""
    aliases = [str(item) for item in (candidate.get("aliases") or [])]
    gold = "；".join(dict.fromkeys(aliases)) or "（未知）"
    passages = [item["text"] for item in (candidate.get("passages") or [])]
    prompt = _evidence_prompt(candidate["query"], gold, passages)
    last_error: str | None = None
    for client in _get_clients(EvidenceVerdict):
        try:
            result = await asyncio.wait_for(
                client["structured"].ainvoke(prompt),
                timeout=float(os.getenv("JUDGE_TIMEOUT_SECONDS", "30")) + 5,
            )
            parsed: EvidenceVerdict | None = result.get("parsed")
            raw = result.get("raw")
            usage = getattr(raw, "usage_metadata", None) or {}
            if parsed is None:
                raise RuntimeError("judge 未返回结构化结果")
            return {
                "answerable": bool(parsed.answerable),
                "confidence": float(parsed.confidence),
                "reason": str(parsed.reason)[:300],
                "model": client["model"],
                "prompt_version": JUDGE_PROMPT_VERSION,
                "input_tokens": int(usage.get("input_tokens") or 0),
                "output_tokens": int(usage.get("output_tokens") or 0),
            }
        except Exception as exc:  # noqa: BLE001 —— 换下一个候选
            last_error = f"{type(exc).__name__}: {exc}"
    return {"answerable": None, "error": last_error, "model": None, "prompt_version": JUDGE_PROMPT_VERSION}


async def judge_holdout_candidates(
    candidates: list[dict[str, Any]],
    *,
    concurrency: int = JUDGE_CONCURRENCY,
) -> list[dict[str, Any]]:
    """对 holdout 泄漏候选做证据判定：片段是否足以回答问题（原地写 candidate['judge']）。"""
    if not candidates:
        return candidates
    started = asyncio.get_event_loop().time()
    results = await gather_limited(
        [lambda candidate=candidate: _judge_evidence_one(candidate) for candidate in candidates],
        concurrency,
    )
    for candidate, verdict in zip(candidates, results):
        candidate["judge"] = verdict
    ok = sum(1 for verdict in results if verdict.get("answerable") is not None)
    leaked = sum(1 for verdict in results if verdict.get("answerable") is True)
    print(
        f"  holdout 证据判定：{ok}/{len(results)} 成功，判定可回答 {leaked} 题"
        f"（{asyncio.get_event_loop().time()-started:.1f}s，"
        f"模型 {next((v.get('model') for v in results if v.get('model')), 'n/a')}）"
    )
    return candidates
