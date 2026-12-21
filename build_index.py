"""Build a local FAISS index for the novel's child chunks using BGE."""

import argparse
import json
import logging
from pathlib import Path

import numpy as np


WORKSPACE_DIR = Path(__file__).resolve().parents[1]
PROJECTS_DIR = Path(__file__).resolve().parents[2]
CHUNKS_DIR = WORKSPACE_DIR / "斗破苍穹_chunks"
MODEL_DIR = PROJECTS_DIR / "models" / "bge-small-zh-v1.5"
VECTORSTORE_DIR = WORKSPACE_DIR / "vectorstore" / "doupo_bge_small"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


def load_jsonl(path: Path) -> list[dict]:
    """Load JSONL records and report malformed rows with their source line."""
    rows = []
    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: 无效的 JSONL 记录") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number}: 每行必须是 JSON 对象")
            rows.append(row)
    return rows


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def validate_chunks(parents: list[dict], children: list[dict]) -> None:
    parent_ids = {row.get("parent_id") for row in parents}
    if None in parent_ids:
        raise ValueError("parents.jsonl 中存在缺少 parent_id 的记录")

    seen_chunk_ids = set()
    for row in children:
        if not row.get("chunk_id"):
            raise ValueError("children.jsonl 中存在缺少 chunk_id 的记录")
        if row["chunk_id"] in seen_chunk_ids:
            raise ValueError(f"子块 ID 重复：{row['chunk_id']}")
        seen_chunk_ids.add(row["chunk_id"])
        if not isinstance(row.get("content"), str) or not row["content"].strip():
            raise ValueError(f"子块 {row['chunk_id']} 的 content 为空或不是字符串")
        if row.get("parent_id") not in parent_ids:
            raise ValueError(
                f"子块 {row['chunk_id']} 引用了不存在的父块：{row.get('parent_id')}"
            )

    if not children:
        raise ValueError("没有可索引的子块")


def build_index(
    chunks_dir: Path,
    model_dir: Path,
    output_dir: Path,
    batch_size: int,
) -> None:
    children_path = chunks_dir / "children.jsonl"
    parents_path = chunks_dir / "parents.jsonl"
    for path in (children_path, parents_path):
        if not path.is_file():
            raise FileNotFoundError(f"找不到分块文件：{path}")
    if not model_dir.is_dir():
        raise FileNotFoundError(f"找不到本地 BGE 模型目录：{model_dir}")
    if batch_size <= 0:
        raise ValueError("batch-size 必须是正整数")

    children = load_jsonl(children_path)
    parents = load_jsonl(parents_path)
    validate_chunks(parents, children)
    logger.info("已加载 %s 个父块、%s 个子块", len(parents), len(children))

    try:
        import faiss
    except ImportError as exc:
        raise ImportError("缺少 FAISS，请在当前 Python 环境安装：pip install faiss-cpu") from exc
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise ImportError(
            "缺少 sentence-transformers，请在当前 Python 环境安装："
            "pip install sentence-transformers"
        ) from exc

    logger.info("加载本地模型：%s", model_dir)
    model = SentenceTransformer(str(model_dir), device="mps")
    texts = [row["content"] for row in children]
    logger.info("开始编码 %s 个子块", len(texts))
    vectors = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    vectors = np.ascontiguousarray(vectors, dtype=np.float32)

    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)

    output_dir.mkdir(parents=True, exist_ok=True)
    index_path = output_dir / "index.faiss"
    faiss.write_index(index, str(index_path))
    write_jsonl(output_dir / "chunks.jsonl", children)
    write_jsonl(output_dir / "parents.jsonl", parents)
    logger.info(
        "向量库已保存：%s（%s 条向量，维度 %s）",
        output_dir,
        index.ntotal,
        index.d,
    )
    logger.info("FAISS 索引：%s", index_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="使用本地 BGE 模型为斗破苍穹子块构建 FAISS 向量索引。"
    )
    parser.add_argument("--chunks-dir", type=Path, default=CHUNKS_DIR)
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    parser.add_argument("--output-dir", type=Path, default=VECTORSTORE_DIR)
    parser.add_argument("--batch-size", type=int, default=32)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    build_index(
        chunks_dir=args.chunks_dir,
        model_dir=args.model_dir,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()
