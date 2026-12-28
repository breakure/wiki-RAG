"""在 RAG.py --eval 生成的结果文件上运行 RAGAS 四项指标评测。

用法：
    python rag_eval.py results/rag/eval_debug.jsonl
    python rag_eval.py results/rag/eval_debug.jsonl --limit 2 --workers 2

需要环境变量 DEEPSEEK_API_KEY（可用 --judge-model/--base-url 切换其他
OpenAI 兼容模型）。逐样本得分和汇总指标默认写入 results/ragas/。
"""

import argparse
import asyncio
import json
import logging
import math
import os
from datetime import datetime
from pathlib import Path

from openai import AsyncOpenAI
from ragas import EvaluationDataset
from ragas.embeddings import HuggingFaceEmbeddings
from ragas.llms import llm_factory
from ragas.metrics.collections import (
    AnswerRelevancy,
    ContextPrecisionWithReference,
    ContextRecall,
    Faithfulness,
)

from config import EMBED_MODEL_DIR, RAGAS_RESULTS_DIR

DEFAULT_JUDGE_MODEL = "deepseek-flash"
DEFAULT_BASE_URL = "https://api.deepseek.com"
MAX_TOKENS = 2048
METRIC_NAMES = (
    "faithfulness",
    "answer_relevancy",
    "context_precision",
    "context_recall",
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def load_rows(path: Path, limit: int = 0) -> list[dict]:
    """用 RAGAS 的数据集加载结果文件，并检查四项指标必需的字段。"""
    if not path.is_file():
        raise FileNotFoundError(f"找不到评测结果文件：{path}")

    # RAGAS 的 from_jsonl 在 Windows 下按系统编码打开文件，这里显式用 UTF-8 读取。
    raw_rows = []
    with path.open(encoding="utf-8") as file:
        for line_no, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                raw_rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: 无效的 JSON 记录") from exc

    rows = EvaluationDataset.from_list(raw_rows).to_list()
    if not rows:
        raise ValueError(f"{path} 中没有样本")

    required = {"user_input", "response", "retrieved_contexts", "reference"}
    for index, row in enumerate(rows, start=1):
        missing = required - row.keys()
        if missing:
            raise ValueError(f"{path} 第 {index} 条缺少字段：{sorted(missing)}")

    return rows[:limit] if limit else rows


def build_metrics(args: argparse.Namespace, api_key: str) -> dict:
    """创建裁判 LLM、本地 embedding 和四项 RAGAS 指标。"""
    client = AsyncOpenAI(api_key=api_key, base_url=args.base_url)
    llm = llm_factory(
        args.judge_model,
        client=client,
        max_tokens=MAX_TOKENS,
        extra_body={"thinking": {"type": "disabled"}},
    )
    embeddings = HuggingFaceEmbeddings(model=str(args.embed_model_dir), device="cpu")

    return {
        "faithfulness": Faithfulness(llm=llm),
        "answer_relevancy": AnswerRelevancy(llm=llm, embeddings=embeddings),
        "context_precision": ContextPrecisionWithReference(
            llm=llm, name="context_precision"
        ),
        "context_recall": ContextRecall(llm=llm),
    }


def metric_inputs(name: str, row: dict) -> dict:
    """按指标要求从结果文件的一行中取出输入字段。"""
    if name == "answer_relevancy":
        return {"user_input": row["user_input"], "response": row["response"]}
    if name == "faithfulness":
        return {
            "user_input": row["user_input"],
            "response": row["response"],
            "retrieved_contexts": row["retrieved_contexts"],
        }
    return {
        "user_input": row["user_input"],
        "reference": row["reference"],
        "retrieved_contexts": row["retrieved_contexts"],
    }


async def score_metric(name: str, metric, row: dict) -> tuple[float | None, str | None]:
    """计算单个指标，失败时记录错误并返回 None，避免整批评测中断。"""
    try:
        result = await metric.ascore(**metric_inputs(name, row))
        value = float(result.value)
    except Exception as exc:
        logger.warning("%s 评分失败：%s", name, exc)
        return None, f"{type(exc).__name__}: {exc}"
    return (None if math.isnan(value) else value), None


async def score_sample(
    row: dict, metrics: dict, semaphore: asyncio.Semaphore
) -> tuple[dict, dict]:
    async with semaphore:
        outcomes = await asyncio.gather(
            *(score_metric(name, metric, row) for name, metric in metrics.items())
        )
    scores = {}
    errors = {}
    for name, (value, error) in zip(metrics, outcomes):
        scores[name] = value
        if error:
            errors[name] = error
    return scores, errors


async def evaluate_rows(
    rows: list[dict], metrics: dict, workers: int
) -> tuple[list[dict], list[dict]]:
    """并发评测所有样本，同时限制并发样本数。"""
    semaphore = asyncio.Semaphore(workers)

    async def evaluate_one(index: int) -> tuple[int, dict, dict]:
        scores, errors = await score_sample(rows[index], metrics, semaphore)
        return index, scores, errors

    tasks = [asyncio.create_task(evaluate_one(index)) for index in range(len(rows))]
    scores = [{} for _ in rows]
    errors = [{} for _ in rows]
    completed = 0
    for task in asyncio.as_completed(tasks):
        index, sample_scores, sample_errors = await task
        scores[index] = sample_scores
        errors[index] = sample_errors
        completed += 1
        print(f"[{completed}/{len(rows)}] {rows[index]['user_input'][:40]}")
    return scores, errors


def mean(values: list[float | None]) -> float | None:
    valid = [value for value in values if value is not None]
    return sum(valid) / len(valid) if valid else None


def output_paths(input_path: Path, output: Path | None) -> tuple[Path, Path]:
    output = output or RAGAS_RESULTS_DIR / f"{input_path.stem}_ragas.jsonl"
    summary = output.with_name(f"{output.stem}_summary.json")
    return output, summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="在 RAG 评测结果上运行 RAGAS 四项指标")
    parser.add_argument("input", type=Path, help="RAG.py --eval 生成的结果 JSONL")
    parser.add_argument(
        "--output",
        type=Path,
        help="逐样本得分文件，默认 results/ragas/<输入名>_ragas.jsonl",
    )
    parser.add_argument("--limit", type=int, default=0, help="最多评测多少条，0 表示全部")
    parser.add_argument(
        "--judge-model", default=DEFAULT_JUDGE_MODEL, help="裁判模型，默认 deepseek-flash"
    )
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL, help="裁判模型 API 地址")
    parser.add_argument(
        "--embed-model-dir",
        type=Path,
        default=EMBED_MODEL_DIR,
        help="answer_relevancy 使用的本地 BGE 模型目录",
    )
    parser.add_argument("--workers", type=int, default=4, help="并发评测的样本数，默认 4")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.limit < 0:
        raise ValueError("limit 必须大于等于 0")
    if args.workers <= 0:
        raise ValueError("workers 必须是正整数")

    api_key = os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        raise SystemExit("请先设置环境变量 DEEPSEEK_API_KEY")

    input_path = args.input.resolve()
    rows = load_rows(input_path, args.limit)
    output_path, summary_path = output_paths(input_path, args.output)
    metrics = build_metrics(args, api_key)

    print(f"输入：{input_path}")
    print(f"样本数：{len(rows)}，裁判模型：{args.judge_model}")
    scores, errors = asyncio.run(evaluate_rows(rows, metrics, args.workers))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="\n") as file:
        for row, sample_scores, sample_errors in zip(rows, scores, errors):
            record = {**row, **sample_scores}
            if sample_errors:
                record["ragas_errors"] = sample_errors
            file.write(json.dumps(record, ensure_ascii=False) + "\n")

    summary = {
        "input": str(input_path),
        "samples": len(rows),
        "judge_model": args.judge_model,
        "metrics": {
            name: mean([sample.get(name) for sample in scores])
            for name in METRIC_NAMES
        },
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    print("\nRAGAS 指标：")
    for name, value in summary["metrics"].items():
        print(f"  {name}: {value:.4f}" if value is not None else f"  {name}: N/A")
    print(f"\n逐样本得分：{output_path}")
    print(f"汇总结果：{summary_path}")


if __name__ == "__main__":
    main()
