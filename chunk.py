"""将 wiki_zh 数据集切分为满足 bge-small-zh-v1.5 输入长度限制的重叠文本块。

bge-small-zh-v1.5 单条输入最多 512 个 token（含 [CLS]、[SEP]），
这里按 token 计数切分，优先在句号、问号、换行等句子边界处断开。

用法：
    python chunk.py                                   # 处理整个 wiki_zh
    python chunk.py --input wiki_zh/AA/wiki_00        # 只处理一个文件
"""

import argparse
import json
from bisect import bisect_left
from pathlib import Path
from typing import Iterator

ROOT = Path(__file__).resolve().parent
DEFAULT_INPUT = ROOT / "wiki_zh"
DEFAULT_OUTPUT = ROOT / "chunks"
DEFAULT_MODEL = ROOT.parent / "models" / "bge-small-zh-v1.5"

MAX_TOKENS = 512  # 单条输入上限（含特殊 token）
OVERLAP = 64      # 相邻文本块重叠的 token 数
BOUNDARY_CHARS = "。！？；\n.!?;"


def load_tokenizer(model_dir: Path = DEFAULT_MODEL):
    """直接加载 BERT 的 tokenizer.json，无需加载模型权重。"""
    from tokenizers import Tokenizer

    path = model_dir / "tokenizer.json"
    if not path.is_file():
        raise FileNotFoundError(f"找不到分词器文件：{path}")
    tokenizer = Tokenizer.from_file(str(path))
    tokenizer.no_truncation()  # 不自动截断，切分长度由本脚本控制
    tokenizer.no_padding()
    return tokenizer


def split_text(
    text: str,
    tokenizer,
    max_tokens: int = MAX_TOKENS,
    overlap: int = OVERLAP,
) -> Iterator[tuple[str, int, int]]:
    """把一段文本切成若干块，返回 (文本, 起始字符位置, 结束字符位置)。"""
    special_tokens = len(tokenizer.encode("", add_special_tokens=True).ids)
    budget = max_tokens - special_tokens
    if budget <= 0:
        raise ValueError("max_tokens 必须大于特殊 token 的数量")
    if not 0 <= overlap < budget:
        raise ValueError("overlap 必须大于等于 0 且小于每块可用的 token 数")

    encoding = tokenizer.encode(text, add_special_tokens=False)
    offsets = encoding.offsets
    if not offsets:
        return
    starts = [start for start, _ in offsets]
    total = len(offsets)

    index = 0
    while index < total:
        stop = min(index + budget, total)
        start_char = offsets[index][0]
        end_char = offsets[stop - 1][1]

        if stop < total:
            end_char = _cut_at_boundary(text, start_char, end_char)

        content = text[start_char:end_char].strip()
        if content:
            # 兜底：确认模型实际看到的内容不超过上限
            token_count = len(tokenizer.encode(content, add_special_tokens=True).ids)
            if token_count > max_tokens:
                content, end_char = _shrink(
                    text, start_char, end_char, tokenizer, budget
                )
            yield content, start_char, end_char

        if stop >= total:
            break

        # 下一块从 end_char 之前 overlap 个 token 处开始，保留重叠
        after = bisect_left(starts, end_char, index, total)
        if after <= index:
            after = index + 1
        index = max(index + 1, after - overlap)


def _cut_at_boundary(text: str, start: int, end: int) -> int:
    """在 [start, end] 的后半段寻找句末标点，找不到就按 token 边界硬切。"""
    floor = start + (end - start) // 2
    cut = -1
    for char in BOUNDARY_CHARS:
        cut = max(cut, text.rfind(char, floor, end))
    return cut + 1 if cut >= 0 else end


def _shrink(text: str, start: int, end: int, tokenizer, budget: int) -> tuple[str, int]:
    """极少见的情况下按 token 数重新收缩到上限以内。"""
    raw = text[start:end]
    content = raw.strip()
    lead = len(raw) - len(raw.lstrip())
    offsets = tokenizer.encode(content, add_special_tokens=False).offsets
    cut = offsets[min(budget, len(offsets)) - 1][1]
    return content[:cut].strip(), start + lead + cut


def chunk_record(
    record: dict,
    source: str,
    line_no: int,
    tokenizer,
    max_tokens: int = MAX_TOKENS,
    overlap: int = OVERLAP,
) -> Iterator[dict]:
    """把一条 wiki 记录切成多个文本块，并带上来源等元数据。"""
    text = record.get("text") or ""
    for chunk_index, (content, start, end) in enumerate(
        split_text(text, tokenizer, max_tokens, overlap), start=1
    ):
        yield {
            "chunk_id": f"{source}:{line_no}:{chunk_index:04d}",
            "source": source,
            "id": record.get("id"),
            "title": record.get("title"),
            "url": record.get("url"),
            "start": start,
            "end": end,
            "content": content,
        }


def iter_chunks(
    path: Path,
    tokenizer,
    source: str,
    max_tokens: int = MAX_TOKENS,
    overlap: int = OVERLAP,
) -> Iterator[dict]:
    """逐行读取一个 wiki 数据文件并产出文本块。"""
    with path.open(encoding="utf-8") as file:
        for line_no, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: 无效的 JSON 记录") from exc
            yield from chunk_record(
                record, source, line_no, tokenizer, max_tokens, overlap
            )


def process_file(
    path: Path,
    root: Path,
    output_root: Path,
    tokenizer,
    max_tokens: int = MAX_TOKENS,
    overlap: int = OVERLAP,
) -> int:
    """处理一个数据文件，按原目录结构写入 output_root 下的 jsonl。"""
    relative = path.relative_to(root).as_posix()
    output = output_root / Path(relative).with_suffix(".jsonl")
    output.parent.mkdir(parents=True, exist_ok=True)

    count = 0
    with output.open("w", encoding="utf-8", newline="\n") as file:
        for chunk in iter_chunks(path, tokenizer, relative, max_tokens, overlap):
            file.write(json.dumps(chunk, ensure_ascii=False) + "\n")
            count += 1
    return count


def collect_files(input_path: Path) -> tuple[list[Path], Path]:
    """返回待处理的文件列表和数据根目录。"""
    if input_path.is_file():
        return [input_path], input_path.parent
    files = sorted(
        path
        for path in input_path.rglob("*")
        if path.is_file() and not path.name.startswith(".")
    )
    return files, input_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="将 wiki_zh 文本切分为重叠的 RAG 文本块")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="输入文件或目录")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="输出目录，默认 chunks")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="BGE 模型目录（读取 tokenizer.json）")
    parser.add_argument("--max-tokens", type=int, default=MAX_TOKENS, help="单块 token 上限，默认 512")
    parser.add_argument("--overlap", type=int, default=OVERLAP, help="相邻块重叠 token 数，默认 64")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_path = args.input.resolve()
    if not input_path.exists():
        raise FileNotFoundError(f"找不到输入路径：{input_path}")

    tokenizer = load_tokenizer(args.model)
    files, root = collect_files(input_path)
    output_root = args.output.resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    total_chunks = 0
    for number, path in enumerate(files, start=1):
        total_chunks += process_file(
            path, root, output_root, tokenizer, args.max_tokens, args.overlap
        )
        if number % 50 == 0 or number == len(files):
            print(f"[{number}/{len(files)}] 已处理，累计 {total_chunks} 个文本块", flush=True)

    print(f"完成：{len(files)} 个文件，{total_chunks} 个文本块 -> {output_root}")


if __name__ == "__main__":
    main()
