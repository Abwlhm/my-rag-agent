"""paths.py —— 评测目录常量与通用工具（校验和、JSONL 读写、文本归一化）。"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

EVAL_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EVAL_DIR.parent

DATA_DIR = EVAL_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PREPARED_DIR = DATA_DIR / "prepared"
SYNTHETIC_DIR = DATA_DIR / "synthetic"
GOLDEN_DIR = DATA_DIR / "golden"

RUNS_DIR = EVAL_DIR / "runs"
CACHE_DIR = EVAL_DIR / "cache"
CONFIGS_DIR = EVAL_DIR / "configs"
THRESHOLDS_PATH = EVAL_DIR / "thresholds.json"
PRICES_PATH = EVAL_DIR / "prices.json"

# 项目根目录相对路径（Milvus/日志里统一用 posix 风格）
DEFAULT_MILVUS_DB = "rag_eval"


def ensure_dirs() -> None:
    for path in (RAW_DIR, PREPARED_DIR, RUNS_DIR, CACHE_DIR, CONFIGS_DIR, GOLDEN_DIR):
        path.mkdir(parents=True, exist_ok=True)


def slug(text: str, max_len: int = 40) -> str:
    """把任意中文/符号标签变成安全的目录名片段（保留中文，去掉路径分隔符）。"""
    cleaned = re.sub(r"[\\/:*?\"<>|\s]+", "-", (text or "").strip())
    cleaned = re.sub(r"-{2,}", "-", cleaned).strip("-")
    return (cleaned or "run")[:max_len]


def now_stamp() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S")


def make_run_id(suite: str, label: str) -> str:
    return f"{now_stamp()}_{suite}_{slug(label)}"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fp:
        for block in iter(lambda: fp.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_json(obj: Any) -> str:
    payload = json.dumps(obj, ensure_ascii=False, sort_keys=True, default=str)
    return sha256_bytes(payload.encode("utf-8"))


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as fp:
        return json.load(fp)


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fp:
        json.dump(obj, fp, ensure_ascii=False, indent=2)
        fp.write("\n")


def read_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as fp:
        for line in fp:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: Iterable[dict]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as fp:
        for row in rows:
            fp.write(json.dumps(row, ensure_ascii=False))
            fp.write("\n")
            count += 1
    return count


def append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fp:
        fp.write(json.dumps(row, ensure_ascii=False))
        fp.write("\n")


def normalize_text(text: str) -> str:
    """答案/别名匹配口径：去掉所有空白（含全角空格）并转小写（RGB 官方做法）。"""
    if not text:
        return ""
    return re.sub(r"\s+", "", str(text)).lower()


def flatten_strings(value: Any) -> list[str]:
    """把 RGB 的 answer 字段（可能是字符串 / 列表 / 嵌套列表）拍平成字符串列表。"""
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, (list, tuple)):
        out: list[str] = []
        for item in value:
            out.extend(flatten_strings(item))
        return out
    return [str(value)]
