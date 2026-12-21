"""测试 chunk.py 对单个 wiki 数据文件的切分效果。

用法：
    python test_chunk.py
    python test_chunk.py --input wiki_zh/AA/wiki_00 --limit 20
"""

import argparse
import json
from pathlib import Path

from chunk import (
    DEFAULT_MODEL,
    MAX_TOKENS,
    OVERLAP,
    ROOT,
    iter_chunks,
    load_tokenizer,
)

DEFAULT_INPUT = ROOT / "wiki_zh" / "AA" / "wiki_00"
DEFAULT_OUTPUT = ROOT / "chunks_test"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="测试单个 wiki 文件的切块效果")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="单个 wiki_* 数据文件")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="测试输出目录")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="BGE 模型目录")
    parser.add_argument("--max-tokens", type=int, default=MAX_TOKENS, help="单块 token 上限")
    parser.add_argument("--overlap", type=int, default=OVERLAP, help="相邻块重叠 token 数")
    parser.add_argument("--limit", type=int, default=0, help="最多测试多少个文本块，0 表示全部")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    path = args.input.resolve()
    if not path.is_file():
        raise FileNotFoundError(f"找不到输入文件：{path}")

    tokenizer = load_tokenizer(args.model)
    chunks: list[tuple[dict, int]] = []
    for chunk in iter_chunks(path, tokenizer, path.name, args.max_tokens, args.overlap):
        token_count = len(tokenizer.encode(chunk["content"], add_special_tokens=True).ids)
        if not 1 <= token_count <= args.max_tokens:
            raise AssertionError(f"{chunk['chunk_id']} token 数为 {token_count}，超出上限")
        chunks.append((chunk, token_count))
        if args.limit and len(chunks) >= args.limit:
            break

    if not chunks:
        raise AssertionError("没有切出任何文本块")

    # 校验：同一篇文章相邻两块确实存在重叠
    overlap_pairs = 0
    for (prev, _), (current, _) in zip(chunks, chunks[1:]):
        prev_doc = prev["chunk_id"].rsplit(":", 1)[0]
        current_doc = current["chunk_id"].rsplit(":", 1)[0]
        if prev_doc == current_doc:
            if current["start"] >= prev["end"]:
                raise AssertionError(f"{current['chunk_id']} 与上一块没有重叠")
            overlap_pairs += 1

    counts = [count for _, count in chunks]
    print(f"文件：{path}")
    documents = {chunk["chunk_id"].rsplit(":", 1)[0] for chunk, _ in chunks}
    print(f"文本块：{len(chunks)} 个，来自 {len(documents)} 条 wiki 记录")
    print(f"token 数：最小 {min(counts)}，最大 {max(counts)}，平均 {sum(counts) / len(counts):.1f}（上限 {args.max_tokens}）")
    print(f"重叠校验通过：{overlap_pairs} 对相邻块")

    print("\n前 3 个文本块示例：")
    for chunk, token_count in chunks[:3]:
        print(
            f"- {chunk['chunk_id']} | title={chunk['title']} | "
            f"位置 {chunk['start']}-{chunk['end']} | {token_count} tokens"
        )
        print(f"  {chunk['content'][:80]}...")

    output = args.output.resolve() / path.with_suffix(".jsonl").name
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="\n") as file:
        for chunk, _ in chunks:
            file.write(json.dumps(chunk, ensure_ascii=False) + "\n")
    print(f"\n测试结果已写入：{output}")


if __name__ == "__main__":
    main()
