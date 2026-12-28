"""将 data/processed/chunks/ 下的文本块向量化并写入 Chroma 向量库。

使用与 chunk.py 相同的本地 bge-small-zh-v1.5 模型，方便后续用 Chroma 检索。
"""

import argparse
import json
import logging
from collections.abc import Iterator
from pathlib import Path

from config import CHROMA_COLLECTION, CHROMA_DIR, CHUNKS_DIR, EMBED_MODEL_DIR

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def iter_jsonl(path: Path) -> Iterator[dict]:
    """逐行读取 jsonl 文件，忽略空行，报告坏数据所在的行。"""
    with path.open(encoding="utf-8") as file:
        for line_no, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: 无效的 JSON 记录") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_no}: 每行必须是 JSON 对象")
            yield row


def iter_chunks(chunks_dir: Path, limit: int = 0) -> Iterator[dict]:
    """按文件名顺序遍历 chunks 目录下的全部文本块，limit=0 表示不限制。"""
    if not chunks_dir.is_dir():
        raise FileNotFoundError(f"找不到分块目录：{chunks_dir}")

    count = 0
    for path in sorted(chunks_dir.rglob("*.jsonl")):
        for row in iter_jsonl(path):
            if not row.get("chunk_id") or not str(row.get("content", "")).strip():
                raise ValueError(f"{path}: 文本块缺少 chunk_id 或 content")
            yield row
            count += 1
            if limit and count >= limit:
                return
    if count == 0:
        raise ValueError(f"{chunks_dir} 下没有可用的文本块")


def to_metadata(row: dict) -> dict:
    """Chroma 的元数据只支持字符串、数字、布尔值，这里做统一转换。"""
    return {
        "source": str(row.get("source") or ""),
        "wiki_id": str(row.get("id") or ""),
        "title": str(row.get("title") or ""),
        "url": str(row.get("url") or ""),
        "start": int(row.get("start") or 0),
        "end": int(row.get("end") or 0),
    }


def write_batch(collection, model, rows: list[dict], batch_size: int) -> None:
    """编码一批文本块并写入 Chroma。"""
    texts = [row["content"] for row in rows]
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    collection.upsert(
        ids=[row["chunk_id"] for row in rows],
        embeddings=embeddings.tolist(),
        documents=texts,
        metadatas=[to_metadata(row) for row in rows],
    )


def build_index(
    chunks_dir: Path,
    model_dir: Path,
    chroma_dir: Path,
    collection_name: str,
    batch_size: int,
    limit: int,
) -> None:
    if not model_dir.is_dir():
        raise FileNotFoundError(f"找不到本地 BGE 模型目录：{model_dir}")
    if batch_size <= 0:
        raise ValueError("batch-size 必须是正整数")
    if limit < 0:
        raise ValueError("limit 必须大于等于 0")

    import chromadb
    from sentence_transformers import SentenceTransformer

    chroma_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(chroma_dir))
    collection = client.get_or_create_collection(name=collection_name)

    logger.info("加载本地模型：%s", model_dir)
    model = SentenceTransformer(str(model_dir))
    logger.info("模型运行设备：%s", model.device)

    batch: list[dict] = []
    total = 0
    for row in iter_chunks(chunks_dir, limit):
        batch.append(row)
        if len(batch) < batch_size:
            continue
        write_batch(collection, model, batch, batch_size)
        total += len(batch)
        batch = []
        logger.info("已写入 %s 个文本块", total)

    if batch:
        write_batch(collection, model, batch, batch_size)
        total += len(batch)

    logger.info(
        "完成：本次写入 %s 个文本块 -> %s（collection=%s）",
        total,
        chroma_dir,
        collection_name,
    )
    logger.info("集合内现有向量数：%s", collection.count())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="用 bge-small-zh-v1.5 为 wiki 文本块构建 Chroma 索引")
    parser.add_argument("--chunks-dir", type=Path, default=CHUNKS_DIR, help="分块目录，默认 data/processed/chunks")
    parser.add_argument("--model-dir", type=Path, default=EMBED_MODEL_DIR, help="本地 BGE 模型目录")
    parser.add_argument("--chroma-dir", type=Path, default=CHROMA_DIR, help="Chroma 持久化目录")
    parser.add_argument("--collection", default=CHROMA_COLLECTION, help="Chroma 集合名称")
    parser.add_argument("--batch-size", type=int, default=128, help="每批编码并写入的数量，默认 128")
    parser.add_argument("--limit", type=int, default=0, help="最多处理多少个文本块，0 表示全部")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    build_index(
        chunks_dir=args.chunks_dir.resolve(),
        model_dir=args.model_dir.resolve(),
        chroma_dir=args.chroma_dir.resolve(),
        collection_name=args.collection,
        batch_size=args.batch_size,
        limit=args.limit,
    )


if __name__ == "__main__":
    main()
