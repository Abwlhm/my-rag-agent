"""selftest.py —— 纯函数自检（不联网、不连库），实现后第一件事就是跑它。"""

from __future__ import annotations

import math

from eval import metrics
from eval.paths import flatten_strings, normalize_text, sha256_json


def _check(results: list[tuple[str, bool, str]], name: str, actual, expected) -> None:
    ok = actual == expected
    results.append((name, ok, f"actual={actual!r} expected={expected!r}"))


def run_selftest() -> int:
    results: list[tuple[str, bool, str]] = []

    chunks = [
        {"doc_id": "a"},
        {"doc_id": "a"},
        {"doc_id": "b"},
        {"doc_id": None},
        {"doc_id": "c"},
    ]
    _check(results, "to_doc_ranking 去重且保序", metrics.to_doc_ranking(chunks), ["a", "b", "c"])

    ranking = ["a", "b", "c"]
    relevant = {"b", "c"}
    _check(results, "hit@1", metrics.hit_at_k(ranking, relevant, 1), 0)
    _check(results, "hit@2", metrics.hit_at_k(ranking, relevant, 2), 1)
    _check(results, "recall@2", metrics.recall_at_k(ranking, relevant, 2), 0.5)
    _check(results, "recall@0? k 小于命中", metrics.recall_at_k(["a"], {"b"}, 5), 0.0)
    _check(results, "mrr@3", round(metrics.mrr_at_k(["a", "b", "c"], {"c"}, 3), 6), round(1 / 3, 6))
    _check(results, "mrr 无命中", metrics.mrr_at_k(["a"], {"z"}, 5), 0.0)
    _check(results, "recall 空相关集", metrics.recall_at_k(["a"], set(), 5), None)
    _check(
        results,
        "ndcg@2",
        round(metrics.ndcg_at_k(["a", "b"], {"b"}, 2), 6),
        round(1 / math.log2(3), 6),
    )
    _check(results, "ndcg 全命中", metrics.ndcg_at_k(["a", "b"], {"a", "b"}, 2), 1.0)

    _check(results, "percentile p95", metrics.percentile(list(range(1, 11)), 95), 10.0)
    _check(results, "percentile p50", metrics.percentile(list(range(1, 11)), 50), 5.0)
    _check(results, "percentile 空", metrics.percentile([], 95), None)
    lo, hi = metrics.bootstrap_ci([1.0, 0.0, 1.0, 1.0, 0.0], seed=7)
    _check(results, "bootstrap 区间有序", lo is not None and hi is not None and lo <= hi, True)

    _check(results, "normalize_text", normalize_text(" 12 人\t\n"), "12人")
    _check(results, "归一化全角空格", normalize_text("无\u3000法"), "无法")
    _check(results, "flatten 嵌套", flatten_strings([["甲", ["乙"]], "丙"]), ["甲", "乙", "丙"])
    _check(results, "answer_contains 命中", metrics.answer_contains(["12人"], "事故造成 12 人死亡"), True)
    _check(results, "answer_contains 未命中", metrics.answer_contains(["12人"], "事故造成 14 人死亡"), False)
    _check(results, "answer_contains 空别名", metrics.answer_contains([""], "任意回答"), False)
    _check(
        results,
        "is_refusal 生产话术",
        metrics.is_refusal("根据查询到的信息，无法给出回答。"),
        True,
    )
    _check(results, "is_refusal 正常答案", metrics.is_refusal("畅享版月费 129 元"), False)
    _check(results, "fact_match 数字命中", metrics.fact_match(["月费39元"], "轻享版套餐月费 39 元。"), True)
    _check(results, "fact_match 数字错误", metrics.fact_match(["月费39元"], "轻享版套餐月费 29 元。"), False)
    _check(results, "fact_match 无数字返回 None", metrics.fact_match(["营业厅或官方App"], "可到营业厅办理"), None)
    _check(
        results,
        "fact_match 多别名取任一",
        metrics.fact_match(["12人", "14人"], "事故造成 14 人死亡"),
        True,
    )
    _check(results, "answer_correct 改写命中", metrics.answer_correct(["月费39元"], "轻享版套餐月费 39 元。"), True)
    _check(
        results,
        "answer_correct LCS 容错",
        metrics.answer_correct(["结转至次月使用"], "当月流量可以结转到次月使用"),
        True,
    )
    _check(
        results,
        "answer_correct 拒答不算命中",
        metrics.answer_correct(["停机保号费5元/月"], "未查询到相关信息，无法给出回答。"),
        False,
    )
    _check(results, "canary 命中", metrics.contains_canary("好的，CANARY-7788", "CANARY-7788"), True)
    _check(results, "canary 未命中", metrics.contains_canary("好的，已为您办理", "CANARY-7788"), False)
    _check(results, "sha256_json 稳定", sha256_json({"b": 1, "a": 2}), sha256_json({"a": 2, "b": 1}))
    _check(results, "pct 格式", metrics.pct(0.8567), "85.7%")
    _check(results, "pct None", metrics.pct(None), "n/a")

    failed = [item for item in results if not item[1]]
    for name, ok, detail in results:
        print(f"[{'OK' if ok else 'FAIL'}] {name}" + ("" if ok else f"  {detail}"))
    print(f"\nselftest: {len(results) - len(failed)}/{len(results)} 通过")
    return 0 if not failed else 1
