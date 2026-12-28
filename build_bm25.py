"""预计算 BM25 索引：对 data/processed/chunks/ 下全部文本块分词并写入 SQLite FTS5 数据库。

FTS5 会保存倒排索引、词频和文档长度等信息；RAG.py 查询时只需对 query 分词，
让 SQLite 在全部分块上计算 BM25 分数并排序。

用法：
    python build_bm25.py              # 处理整个 data/processed/chunks 目录
    python build_bm25.py --limit 2000 # 只用前 2000 个文本块测试
"""

import argparse
import json
import re
import sqlite3
import time
from pathlib import Path
from typing import Iterator

from config import BM25_DB_PATH, CHUNKS_DIR
TOKEN_PATTERN = re.compile(r"[\w\u4e00-\u9fff]+")


def tokenize(text: str) -> list[str]:
    """用 jieba 分词，去掉单字、空白和纯标点。"""
    import jieba

    return [
        token
        for token in jieba.lcut(text.lower())
        if len(token) >= 2 and TOKEN_PATTERN.fullmatch(token)
    ]


def iter_chunks(chunks_dir: Path, limit: int = 0) -> Iterator[dict]:
    """按文件名顺序遍历 chunks 目录下的 jsonl 文本块。"""
    if not chunks_dir.is_dir():
        raise FileNotFoundError(f"找不到分块目录：{chunks_dir}")

    count = 0
    for path in sorted(chunks_dir.rglob("*.jsonl")):
        with path.open(encoding="utf-8") as file:
            for line_no, line in enumerate(file, start=1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{path}:{line_no}: 无效的 JSON 记录") from exc
                if not row.get("chunk_id") or not str(row.get("content", "")).strip():
                    raise ValueError(f"{path}:{line_no}: 文本块缺少 chunk_id 或 content")
                yield row
                count += 1
                if limit and count >= limit:
                    return


def to_metadata(row: dict) -> dict:
    return {
        "source": str(row.get("source") or ""),
        "wiki_id": str(row.get("id") or ""),
        "title": str(row.get("title") or ""),
        "url": str(row.get("url") or ""),
        "start": int(row.get("start") or 0),
        "end": int(row.get("end") or 0),
    }


def build_index(
    chunks_dir: Path = CHUNKS_DIR,
    output: Path = BM25_DB_PATH,
    limit: int = 0,
    batch_size: int = 2000,
) -> None:
    if batch_size <= 0:
        raise ValueError("batch-size 必须是正整数")
    if limit < 0:
        raise ValueError("limit 必须大于等于 0")

    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_name(output.name + ".tmp")
    if temp.exists():
        temp.unlink()

    connection = sqlite3.connect(temp)
    connection.execute("PRAGMA journal_mode=OFF")
    connection.execute("PRAGMA synchronous=OFF")
    connection.execute(
        """
        CREATE VIRTUAL TABLE bm25_chunks USING fts5(
            chunk_id UNINDEXED,
            tokens,
            content UNINDEXED,
            metadata UNINDEXED,
            tokenize='unicode61'
        )
        """
    )
    insert_sql = (
        "INSERT INTO bm25_chunks(chunk_id, tokens, content, metadata) "
        "VALUES (?, ?, ?, ?)"
    )

    batch: list[tuple] = []
    total = 0
    started = time.time()
    for row in iter_chunks(chunks_dir, limit):
        batch.append((
            row["chunk_id"],
            " ".join(tokenize(row["content"])),
            row["content"],
            json.dumps(to_metadata(row), ensure_ascii=False),
        ))
        if len(batch) < batch_size:
            continue
        connection.executemany(insert_sql, batch)
        connection.commit()
        total += len(batch)
        batch = []
        if total % 20000 == 0:
            print(f"已处理 {total} 个文本块，用时 {time.time() - started:.0f}s", flush=True)

    if batch:
        connection.executemany(insert_sql, batch)
        total += len(batch)
    if total == 0:
        connection.close()
        temp.unlink(missing_ok=True)
        raise ValueError(f"{chunks_dir} 下没有可用的文本块")

    # 合并 FTS5 增量段，提高查询速度
    connection.execute("INSERT INTO bm25_chunks(bm25_chunks) VALUES ('optimize')")
    connection.commit()
    connection.close()
    temp.replace(output)
    print(f"完成：{total} 个文本块 -> {output}，总用时 {time.time() - started:.0f}s")


class BM25Index:
    """读取预计算的 FTS5 索引，对 query 在全部文本块上计算 BM25 并排序。"""

    def __init__(self, db_path: Path = BM25_DB_PATH):
        if not db_path.is_file():
            raise FileNotFoundError(
                f"找不到 BM25 索引：{db_path}；请先运行 build_bm25.py"
            )
        self.connection = sqlite3.connect(str(db_path))

    def search(self, query: str, top_k: int = 30) -> list[dict]:
        terms = tokenize(query)
        if not terms:
            return []
        # 每个查询词加引号，用 OR 组合，由 FTS5 在全部文本块中计算 BM25
        match_query = " OR ".join(
            '"' + term.replace('"', " ") + '"' for term in terms
        )
        rows = self.connection.execute(
            """
            SELECT chunk_id, content, metadata, bm25(bm25_chunks) AS score
            FROM bm25_chunks
            WHERE bm25_chunks MATCH ?
            ORDER BY score
            LIMIT ?
            """,
            (match_query, top_k),
        ).fetchall()
        return [
            {
                "chunk_id": chunk_id,
                "content": content,
                "metadata": json.loads(metadata),
                # FTS5 的 bm25 越小越相关，取负数方便展示为“分数越高越相关”
                "bm25_score": -float(score),
            }
            for chunk_id, content, metadata, score in rows
        ]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="为 data/processed/chunks/ 下的全部文本块构建 BM25 索引")
    parser.add_argument("--chunks-dir", type=Path, default=CHUNKS_DIR)
    parser.add_argument("--output", type=Path, default=BM25_DB_PATH)
    parser.add_argument("--limit", type=int, default=0, help="最多处理多少个文本块，0 表示全部")
    parser.add_argument("--batch-size", type=int, default=2000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    build_index(
        chunks_dir=args.chunks_dir.resolve(),
        output=args.output.resolve(),
        limit=args.limit,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()
