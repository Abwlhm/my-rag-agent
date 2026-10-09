"""store.py —— 一次评测运行（run）的目录读写、元信息与 run 发现。"""

from __future__ import annotations

import platform
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

from eval.paths import (
    PROJECT_ROOT,
    RUNS_DIR,
    append_jsonl,
    read_json,
    read_jsonl,
    sha256_json,
    write_json,
    write_jsonl,
)


def git_info() -> dict[str, Any]:
    """记录 commit 与是否有未提交改动：没有它，跨轮对比的数字无法解释。"""
    info: dict[str, Any] = {"commit": None, "dirty": None}
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if commit.returncode == 0:
            info["commit"] = commit.stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        if status.returncode == 0:
            info["dirty"] = bool(status.stdout.strip())
            info["dirty_files"] = [
                line[3:] for line in status.stdout.splitlines()[:20] if line.strip()
            ]
    except Exception:  # git 不可用不影响评测
        pass
    return info


def environment_info() -> dict[str, Any]:
    return {
        "python": sys.version.split()[0],
        "executable": sys.executable,
        "platform": platform.platform(),
        "cwd": str(Path.cwd()),
    }


def dataset_info(queries: list[dict]) -> dict[str, Any]:
    """评测集规模/分类/哈希：报告里说明"这轮到底测了什么"。"""
    by_category: dict[str, int] = {}
    by_split: dict[str, int] = {}
    for row in queries:
        by_category[row.get("category", "unknown")] = (
            by_category.get(row.get("category", "unknown"), 0) + 1
        )
        by_split[row.get("split", "unknown")] = by_split.get(row.get("split", "unknown"), 0) + 1
    return {
        "n": len(queries),
        "by_category": dict(sorted(by_category.items())),
        "by_split": dict(sorted(by_split.items())),
        "queries_sha256": sha256_json(
            [{k: row.get(k) for k in ("qid", "query", "category", "split")} for row in queries]
        ),
    }


class Run:
    """一个 run 目录：meta + 分层明细 + 指标 + 报告类文件。"""

    def __init__(
        self,
        run_id: str,
        *,
        suite: str,
        label: str,
        kind: str = "eval",
        changes: str = "",
    ) -> None:
        self.run_id = run_id
        self.suite = suite
        self.label = label
        self.kind = kind
        self.dir = RUNS_DIR / run_id
        self.dir.mkdir(parents=True, exist_ok=False)
        self.meta_path = self.dir / "meta.json"
        self.meta: dict[str, Any] = {
            "run_id": run_id,
            "kind": kind,
            "suite": suite,
            "label": label,
            "changes": changes,
            "started_at": datetime.now().isoformat(timespec="seconds"),
            "finished_at": None,
            "git": git_info(),
            "environment": environment_info(),
            "artifacts": {},
        }

    @classmethod
    def open(cls, run_id: str) -> "Run":
        """打开已存在的 run 目录（配合 `run --resume --run-id` 续跑）。"""
        path = RUNS_DIR / run_id
        meta_path = path / "meta.json"
        if not meta_path.is_file():
            raise FileNotFoundError(f"找不到 run：{path}")
        instance = cls.__new__(cls)
        instance.run_id = run_id
        instance.dir = path
        instance.meta_path = meta_path
        instance.meta = read_json(meta_path)
        instance.suite = instance.meta.get("suite", "")
        instance.label = instance.meta.get("label", "")
        instance.kind = instance.meta.get("kind", "eval")
        return instance

    # ---- 明细 ----
    def detail_path(self, layer: str) -> Path:
        return self.dir / f"detail_{layer}.jsonl"

    def append_details(self, layer: str, rows: Iterable[dict]) -> int:
        path = self.detail_path(layer)
        count = 0
        for row in rows:
            append_jsonl(path, row)
            count += 1
        return count

    def load_details(self, layer: str) -> list[dict]:
        path = self.detail_path(layer)
        return read_jsonl(path) if path.is_file() else []

    def existing_qids(self, layer: str) -> set[str]:
        return {row.get("qid") for row in self.load_details(layer)}

    # ---- 元信息与结果 ----
    def save_meta(self, extra: dict[str, Any] | None = None) -> None:
        if extra:
            self.meta.update(extra)
        write_json(self.meta_path, self.meta)

    def finish(self) -> None:
        self.meta["finished_at"] = datetime.now().isoformat(timespec="seconds")
        write_json(self.meta_path, self.meta)

    def save_metrics(self, metrics: dict[str, Any]) -> None:
        write_json(self.dir / "metrics.json", metrics)
        self.meta["artifacts"]["metrics.json"] = "metrics.json"

    def save_details_file(self, layer: str, rows: Iterable[dict]) -> None:
        write_jsonl(self.detail_path(layer), rows)

    def write_text(self, name: str, text: str) -> Path:
        path = self.dir / name
        path.write_text(text, encoding="utf-8")
        self.meta["artifacts"][name] = name
        return path

    def load_metrics(self) -> dict[str, Any] | None:
        path = self.dir / "metrics.json"
        return read_json(path) if path.is_file() else None


def list_runs() -> list[dict[str, Any]]:
    """扫描 runs/ 目录，按 run_id（含时间戳）升序返回。"""
    runs: list[dict[str, Any]] = []
    if not RUNS_DIR.is_dir():
        return runs
    for path in sorted(RUNS_DIR.iterdir()):
        meta_path = path / "meta.json"
        if not meta_path.is_file():
            continue
        try:
            meta = read_json(meta_path)
        except Exception:
            continue
        meta["_dir"] = str(path)
        metrics_path = path / "metrics.json"
        meta["_metrics"] = read_json(metrics_path) if metrics_path.is_file() else None
        meta["_report_exists"] = (path / "report.md").is_file()
        runs.append(meta)
    return runs


def load_run(run_id: str) -> dict[str, Any]:
    path = RUNS_DIR / run_id
    meta_path = path / "meta.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"找不到 run：{path}")
    meta = read_json(meta_path)
    meta["_dir"] = str(path)
    metrics_path = path / "metrics.json"
    meta["_metrics"] = read_json(metrics_path) if metrics_path.is_file() else None
    return meta


def latest_run(suite: str | None = None, *, kind: str | None = None) -> dict[str, Any] | None:
    candidates = [
        run
        for run in list_runs()
        if (suite is None or run.get("suite") == suite) and (kind is None or run.get("kind") == kind)
    ]
    return candidates[-1] if candidates else None
