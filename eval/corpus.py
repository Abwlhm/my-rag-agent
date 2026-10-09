"""corpus.py —— 把评测语料切分 / 向量化 / 写入隔离集合。

隔离策略（不碰生产数据）：
    Milvus 库：rag_eval（eval/config.py 注入 db.milvus.client.db_name）
    集合名    ：eval_<suite>
    chunk 主键：<doc_id>_<序号>（沿用生产约定，便于回溯）
切分器直接复用生产 `rag_component.splitter.split_docs`，保证与线上同口径。
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

from eval.async_utils import gather_limited, retry_async
from eval.config import apply_overrides, effective_config, load_suite, project_rel
from eval.paths import PREPARED_DIR, PROJECT_ROOT, read_jsonl, sha256_json, write_json
from eval.datasets.golden import load_docs


def _corpus_rows(suite_cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """RGB 用 prepared/corpus.jsonl；golden 用 synthetic/docs/*.md。"""
    corpus_path = suite_cfg.get("corpus")
    if corpus_path and Path(corpus_path).is_file():
        return read_jsonl(Path(corpus_path))
    docs_dir = suite_cfg.get("synthetic_docs_dir")
    if docs_dir and Path(docs_dir).is_dir():
        return [
            {"doc_id": doc_id, "text": text, "origin": "synthetic"}
            for doc_id, text in load_docs(Path(docs_dir)).items()
        ]
    raise FileNotFoundError(f"suite {suite_cfg['name']} 既没有 corpus 文件，也没有 synthetic_docs_dir")


def _chunks_for_corpus(rows: list[dict[str, Any]], suite: str) -> list[dict[str, Any]]:
    """按生产切分器切分，并给每个 chunk 补 metadata（doc_id/source/chunk_index 等）。"""
    from langchain_core.documents import Document

    from rag_component.splitter import split_docs

    chunks: list[dict[str, Any]] = []
    for row in rows:
        doc_id = row["doc_id"]
        source = f"eval/{suite}/{doc_id}"
        documents = split_docs(
            [Document(page_content=row["text"], metadata={"doc_id": doc_id, "source": source})]
        )
        for index, document in enumerate(documents):
            chunks.append(
                {
                    "id": f"{doc_id}_{index}",
                    "text": document.page_content,
                    "source": source,
                    "metadata": {
                        "doc_id": doc_id,
                        "source": source,
                        "chunk_index": index,
                        "origin": row.get("origin", "unknown"),
                        "dataset": suite,
                    },
                }
            )
    return chunks


async def _embed_texts(texts: list[str], *, batch: int, concurrency: int) -> list[list[float]]:
    from rag_component.embedding import embedding_model

    vectors: list[list[float] | None] = [None] * len(texts)
    batches = list(range(0, len(texts), batch))

    async def work(start: int) -> None:
        part = texts[start : start + batch]
        result = await retry_async(
            lambda: embedding_model.aembed_documents(part),
            label=f"embed[{start}:{start + len(part)}]",
        )
        vectors[start : start + len(part)] = result

    print(f"  向量化 {len(texts)} 个 chunk（batch={batch}, concurrency={concurrency}）...")
    await gather_limited([lambda start=start: work(start) for start in batches], concurrency)
    missing = [index for index, vector in enumerate(vectors) if vector is None]
    if missing:
        raise RuntimeError(f"有 {len(missing)} 个 chunk 没拿到向量，例如第 {missing[:5]} 个")
    return [vector for vector in vectors if vector is not None]


async def build_corpus(
    suite: str,
    *,
    force: bool = False,
    embed_batch: int = 32,
    upsert_batch: int = 500,
    concurrency: int = 4,
) -> int:
    from db.milvus import client as milvus

    suite_cfg = load_suite(suite)
    applied = apply_overrides(milvus_db=suite_cfg["milvus_db"], collection=suite_cfg["collection"])
    print(f"目标集合：{suite_cfg['milvus_db']}.{suite_cfg['collection']}（注入：{applied}）")

    rows = _corpus_rows(suite_cfg)
    chunks = _chunks_for_corpus(rows, suite)
    texts = [chunk["text"] for chunk in chunks]
    corpus_checksum = sha256_json(
        [{"doc_id": row["doc_id"], "text": row.get("text", "")} for row in rows]
    )
    print(f"语料：{len(rows)} 篇文档 → {len(chunks)} 个 chunk（checksum={corpus_checksum[:12]}）")

    await milvus.ensure_docs_collection()
    client = milvus.get_client()
    exists = await client.has_collection(collection_name=milvus.collection_name)
    if exists:
        current = await milvus.count_chunks()
        if current and not force:
            raise RuntimeError(
                f"集合 {milvus.collection_name} 已有 {current} 个 chunk；"
                "如要按当前语料重建请加 --force"
            )
        if force:
            print(f"  删除旧集合（当前 {current} 个 chunk）...")
            await client.drop_collection(collection_name=milvus.collection_name)
            milvus._ready = False
            await milvus.ensure_docs_collection()

    expected_chunks = len(chunks)
    started = time.perf_counter()
    vectors = await _embed_texts(texts, batch=embed_batch, concurrency=concurrency)

    print(f"  写入 Milvus（每批 {upsert_batch} 行）...")
    for start in range(0, len(chunks), upsert_batch):
        part = chunks[start : start + upsert_batch]
        data_rows = [
            {
                "id": chunk["id"],
                "dense_vector": vectors[start + offset],
                "text": chunk["text"],
                "source": chunk["source"],
                "metadata": chunk["metadata"],
            }
            for offset, chunk in enumerate(part)
        ]
        await retry_async(
            lambda rows_batch=data_rows: milvus.upsertToMilvus(rows_batch),  # type: ignore[arg-type]
            label=f"upsert[{start}]",
        )
        print(f"    已写入 {min(start + len(part), expected_chunks)}/{expected_chunks}")

    actual = await milvus.count_chunks()
    elapsed = time.perf_counter() - started
    if actual != expected_chunks:
        raise RuntimeError(f"写入校验失败：期望 {expected_chunks}，实际 {actual}")

    manifest = {
        "suite": suite,
        "milvus_db": milvus.db_name,
        "collection": milvus.collection_name,
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "docs": len(rows),
        "chunks": actual,
        "corpus_checksum": corpus_checksum,
        "built_seconds": round(elapsed, 1),
        "source_convention": f"eval/{suite}/<doc_id>",
        "effective_config": effective_config(),
        "applied_overrides": applied,
    }
    target_dir = PREPARED_DIR / suite
    target_dir.mkdir(parents=True, exist_ok=True)
    write_json(target_dir / "corpus_stats.json", manifest)
    print(
        f"完成：{actual} 个 chunk，用时 {elapsed:.1f}s；"
        f"统计写入 {project_rel(target_dir / 'corpus_stats.json')}"
    )
    return 0


async def build_corpus_cli(
    suite: str,
    *,
    force: bool,
    embed_batch: int,
    upsert_batch: int,
    concurrency: int,
) -> int:
    from db.postgres import connection

    try:
        return await build_corpus(
            suite,
            force=force,
            embed_batch=embed_batch,
            upsert_batch=upsert_batch,
            concurrency=concurrency,
        )
    finally:
        # Milvus 客户端由 db 层单例持有；这里只关 Postgres（本命令一般不会建池）
        try:
            await connection.close()
        except Exception:
            pass


async def clean_cli(args) -> int:
    from db.milvus import client as milvus
    from db.postgres import connection
    from db.postgres import sessions

    rc = 0
    try:
        if args.collection:
            if not args.suite:
                raise SystemExit("--collection 需要同时指定 --suite")
            suite_cfg = load_suite(args.suite)
            apply_overrides(milvus_db=suite_cfg["milvus_db"], collection=suite_cfg["collection"])
            # 只切库、不 ensure 集合：避免为了删除反而先建出一个空集合
            await milvus.create_rag_db()
            client = milvus.get_client()
            if await client.has_collection(collection_name=milvus.collection_name):
                dropped = await milvus.count_chunks()
                await client.drop_collection(collection_name=milvus.collection_name)
                milvus._ready = False
                print(f"已删除集合 {milvus.db_name}.{milvus.collection_name}（{dropped} 个 chunk）")
            else:
                print(f"集合不存在：{milvus.collection_name}")

        if args.threads:
            prefix = f"eval-{args.run}-" if args.run else "eval-"
            threads = await sessions.list_threads()
            targets = [row["thread_id"] for row in threads if str(row["thread_id"]).startswith(prefix)]
            for thread_id in targets:
                await sessions.delete_thread(thread_id)
            print(f"已删除 {len(targets)} 个评测会话（前缀 {prefix}）")
    finally:
        try:
            await milvus.aclose()
        except Exception:
            pass
        try:
            await connection.close()
        except Exception:
            pass
    return rc
