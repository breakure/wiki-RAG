"""基于 wiki_zh 的 RAG：Chroma 向量检索 + 全量 BM25 检索 + RRF 融合 + reranker 精排 + 本地 Qwen 生成。

评测：
    python RAG.py --eval
    python RAG.py --eval --eval-limit 5 --eval-output results/rag/eval.jsonl

评测会递归读取 data/eval 下的全部 JSONL 评测集，逐条检索并生成回答，结果写入
results/rag/，检索详情和运行配置写入 results/runs/。
每条结果包含 RAGAS SingleTurnSample 使用的字段：user_input、response、
retrieved_contexts、reference、reference_contexts、retrieved_context_ids、
reference_context_ids，可直接用 RAGAS 加载，例如：
    from ragas import EvaluationDataset
    dataset = EvaluationDataset.from_jsonl("results/rag/eval_results_xxx.jsonl")
同时生成 *_details.jsonl（检索排名、chunk_id、耗时等诊断信息）和
*_meta.json（本次评测使用的模型与参数）。
"""

import argparse
import json
import logging
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from build_bm25 import BM25Index
from config import (
    BM25_DB_PATH,
    CHROMA_COLLECTION,
    CHROMA_DIR,
    EMBED_MODEL_DIR,
    EVAL_DIR,
    QWEN_MODEL_DIR,
    RAG_RESULTS_DIR,
    RERANK_MODEL_DIR,
    RUNS_DIR,
)

CANDIDATE_K = 30  # RRF 候选池大小，同时也是向量召回数与 BM25 返回数
FINAL_K = 5       # reranker 精排后最终送入提示词的资料数
RERANK_MAX_LENGTH = 512  # reranker 输入的 query+候选文本最大长度

SYSTEM_PROMPT = """你是一个基于维基百科资料回答问题的助手。
请遵守以下规则：
1. 只根据【检索资料】回答，不要编造资料中没有的信息。
2. 如果资料不足以回答，请明确说明“检索到的资料不足以回答这个问题”。
3. 使用简体中文，简洁作答，并标注引用的资料编号。"""

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


@dataclass
class EvalSample:
    """一条评测样本，字段名兼容 RAGAS 评测集。"""

    source_file: str
    line_number: int
    user_input: str
    reference: str | None
    reference_contexts: list[str]
    reference_chunk_ids: list[str]
    persona_name: str | None = None
    query_style: str | None = None
    query_length: str | None = None
    synthesizer_name: str | None = None

    @property
    def sample_id(self) -> str:
        return f"{self.source_file}:{self.line_number}"


def select_device(requested: str) -> str:
    import torch

    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class WikiRAG:
    def __init__(
        self,
        chroma_dir: Path = CHROMA_DIR,
        collection_name: str = CHROMA_COLLECTION,
        embed_model_dir: Path = EMBED_MODEL_DIR,
        rerank_model_dir: Path = RERANK_MODEL_DIR,
        generation_model_dir: Path | None = None,
        bm25_index_path: Path = BM25_DB_PATH,
        device: str = "auto",
        max_new_tokens: int = 512,
    ):
        if not chroma_dir.is_dir():
            raise FileNotFoundError(f"找不到 Chroma 目录：{chroma_dir}；请先运行 build_vector.py")
        if not embed_model_dir.is_dir():
            raise FileNotFoundError(f"找不到本地 BGE 模型目录：{embed_model_dir}")
        if not rerank_model_dir.is_dir():
            raise FileNotFoundError(
                f"找不到本地 reranker 模型目录：{rerank_model_dir}；"
                "请检查环境变量 MODEL_DIR（模型根目录）或使用 --rerank-model-dir 指定 reranker 目录"
            )
        generation_model_dir = generation_model_dir or QWEN_MODEL_DIR
        print(f"使用生成模型目录：{generation_model_dir}")
        if not generation_model_dir.is_dir():
            raise FileNotFoundError(
                f"找不到生成模型目录：{generation_model_dir}；"
                "请检查环境变量 MODEL_DIR（模型根目录）或使用 --model-dir 指定 Qwen 目录"
            )

        self.chroma_dir = chroma_dir
        self.collection_name = collection_name
        self.embed_model_dir = embed_model_dir
        self.rerank_model_dir = rerank_model_dir
        self.generation_model_dir = generation_model_dir
        self.bm25_index_path = bm25_index_path
        self.bm25 = BM25Index(bm25_index_path)

        try:
            import chromadb
            import torch
            from sentence_transformers import SentenceTransformer
            from transformers import (
                AutoModelForCausalLM,
                AutoModelForSequenceClassification,
                AutoTokenizer,
            )
        except ImportError as exc:
            raise ImportError(
                "缺少 chromadb、sentence-transformers、transformers 或 PyTorch"
            ) from exc

        self.device = select_device(device)
        self.max_new_tokens = max_new_tokens

        client = chromadb.PersistentClient(path=str(chroma_dir))
        self.collection = client.get_collection(collection_name)
        self.count = self.collection.count()
        if self.count == 0:
            raise ValueError(f"Chroma 集合 {collection_name} 中没有向量")

        logger.info("加载 BGE 模型：%s（device=%s）", embed_model_dir, self.device)
        self.embedding_model = SentenceTransformer(str(embed_model_dir), device=self.device)

        logger.info("加载 reranker 模型：%s（device=%s）", rerank_model_dir, self.device)
        model_dtype = torch.float16 if self.device in ("mps", "cuda") else torch.float32
        self.rerank_tokenizer = AutoTokenizer.from_pretrained(
            str(rerank_model_dir), local_files_only=True
        )
        self.rerank_model = AutoModelForSequenceClassification.from_pretrained(
            str(rerank_model_dir),
            dtype=model_dtype,
            local_files_only=True,
        ).to(self.device)
        self.rerank_model.eval()

        logger.info("加载生成模型：%s（device=%s）", generation_model_dir, self.device)
        self.tokenizer = AutoTokenizer.from_pretrained(
            str(generation_model_dir), local_files_only=True
        )
        self.generation_model = AutoModelForCausalLM.from_pretrained(
            str(generation_model_dir),
            dtype=model_dtype,
            local_files_only=True,
        ).to(self.device)
        self.generation_model.eval()

    def search_vector(self, query: str, k: int = CANDIDATE_K) -> list[dict]:
        """用 BGE 编码 query，从 Chroma 中召回最相似的 k 个文本块。"""
        k = min(k, self.count)
        embedding = self.embedding_model.encode(
            [query], convert_to_numpy=True, normalize_embeddings=True
        )
        result = self.collection.query(
            query_embeddings=embedding.tolist(),
            n_results=k,
            include=["documents", "metadatas", "distances"],
        )
        return [
            {
                "chunk_id": chunk_id,
                "content": document,
                "metadata": metadata or {},
                "distance": float(distance),
            }
            for chunk_id, document, metadata, distance in zip(
                result["ids"][0],
                result["documents"][0],
                result["metadatas"][0],
                result["distances"][0],
            )
        ]

    @staticmethod
    def fuse(
        vector_results: list[dict],
        bm25_results: list[dict],
        top_k: int = CANDIDATE_K,
        rrf_k: int = 60,
    ) -> list[dict]:
        """用 RRF 融合向量排名和 BM25 排名，返回候选池（默认 30 条）供 reranker 精排。"""
        fused: dict[str, dict] = {}
        for method, results in (("vector", vector_results), ("bm25", bm25_results)):
            for rank, result in enumerate(results, start=1):
                entry = fused.setdefault(
                    result["chunk_id"],
                    {
                        "chunk_id": result["chunk_id"],
                        "content": result["content"],
                        "metadata": result["metadata"],
                        "vector_rank": None,
                        "bm25_rank": None,
                        "distance": result.get("distance"),
                        "bm25_score": result.get("bm25_score"),
                        "rrf_score": 0.0,
                    },
                )
                entry[f"{method}_rank"] = rank
                if method == "bm25":
                    entry["bm25_score"] = result["bm25_score"]
                entry["rrf_score"] += 1.0 / (rrf_k + rank)
        return sorted(fused.values(), key=lambda item: item["rrf_score"], reverse=True)[:top_k]

    def rerank(
        self,
        query: str,
        candidates: list[dict],
        top_k: int = FINAL_K,
        max_length: int = RERANK_MAX_LENGTH,
    ) -> list[dict]:
        """用本地 reranker 模型计算 query 与候选文本的相关性，选出最终 top_k。"""
        if not candidates:
            return []
        import torch

        pairs = [(query, candidate["content"]) for candidate in candidates]
        inputs = self.rerank_tokenizer(
            pairs,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        ).to(self.device)
        with torch.inference_mode():
            logits = self.rerank_model(**inputs).logits
        scores = torch.sigmoid(logits.view(-1).float()).tolist()
        ranked = [
            {**candidate, "rerank_score": float(score)}
            for candidate, score in zip(candidates, scores)
        ]
        ranked.sort(key=lambda item: item["rerank_score"], reverse=True)
        return ranked[:top_k]

    def retrieve(self, query: str, top_k: int = FINAL_K, candidate_k: int = CANDIDATE_K) -> list[dict]:
        if not query.strip():
            raise ValueError("问题不能为空")
        vector_results = self.search_vector(query, candidate_k)
        # BM25 在 build_bm25.py 预计算的索引中检索全部文本块
        bm25_results = self.bm25.search(query, candidate_k)
        candidates = self.fuse(vector_results, bm25_results, top_k=candidate_k)
        rerank_started = time.perf_counter()
        results = self.rerank(query, candidates, top_k=top_k)
        rerank_seconds = time.perf_counter() - rerank_started
        print(
            f"Reranker 耗时：{rerank_seconds:.3f}s"
            f"（候选 {len(candidates)} 条 → 保留 {len(results)} 条）",
            flush=True,
        )
        return results

    @staticmethod
    def build_context(results: list[dict]) -> str:
        sections = []
        for index, result in enumerate(results, start=1):
            title = result["metadata"].get("title") or "未命名"
            sections.append(f"【资料{index}｜{title}】\n{result['content']}")
        return "\n\n".join(sections)

    @staticmethod
    def build_eval_context(result: dict) -> str:
        """把单个检索块整理成评测用的上下文文本（包含标题，便于 RAGAS 对齐）。"""
        title = str(result["metadata"].get("title") or "").strip()
        content = result["content"]
        if title and not content.lstrip().startswith(title):
            return f"{title}\n{content}"
        return content

    def generate(self, query: str, results: list[dict]) -> str:
        import torch

        context = self.build_context(results) or "（没有检索到相关资料）"
        user_prompt = (
            f"【检索资料】\n{context}\n\n"
            f"【问题】\n{query}\n\n"
            "请依据检索资料回答。"
        )
        prompt = self.tokenizer.apply_chat_template(
            [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        with torch.inference_mode():
            output_ids = self.generation_model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
            )
        prompt_length = inputs["input_ids"].shape[1]
        return self.tokenizer.decode(
            output_ids[0, prompt_length:], skip_special_tokens=True
        ).strip()


def print_results(results: list[dict]) -> None:
    print("\n【检索结果】")
    for rank, result in enumerate(results, start=1):
        metadata = result["metadata"]
        print(
            f"{rank}. title={metadata.get('title', '')} "
            f"chunk_id={result['chunk_id']} "
            f"RRF={result['rrf_score']:.4f} "
            f"rerank={result.get('rerank_score', 0.0):.4f} "
            f"vector_rank={result['vector_rank']} "
            f"bm25_rank={result['bm25_rank']}"
        )


def answer(rag: WikiRAG, question: str, args: argparse.Namespace) -> None:
    results = rag.retrieve(question, top_k=args.top_k, candidate_k=args.candidate_k)
    print_results(results)
    print("\n【回答】")
    print(rag.generate(question, results) or "（模型未生成文本）")


def _as_string_list(value: object, field_name: str) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list):
        raise ValueError(f"{field_name} 必须是字符串或字符串列表")
    return [str(item) for item in value if str(item).strip()]


def load_eval_samples(eval_dir: Path, limit: int = 0) -> list[EvalSample]:
    """递归读取评测目录下所有 JSONL 文件；limit=0 表示不限制条数。"""
    if not eval_dir.is_dir():
        raise FileNotFoundError(f"找不到评测集目录：{eval_dir}")
    paths = sorted(eval_dir.rglob("*.jsonl"))
    if not paths:
        raise FileNotFoundError(f"{eval_dir} 下没有 JSONL 评测集文件")

    samples: list[EvalSample] = []
    for path in paths:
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

                user_input = row.get("user_input")
                if not isinstance(user_input, str) or not user_input.strip():
                    user_input = row.get("question") or row.get("query")
                if not isinstance(user_input, str) or not user_input.strip():
                    raise ValueError(f"{path}:{line_no}: 缺少 user_input")

                reference = row.get("reference")
                if reference is None:
                    reference = row.get("ground_truth")
                if reference is None:
                    reference = row.get("answer")

                reference_contexts = row.get("reference_contexts")
                if reference_contexts is None:
                    reference_contexts = row.get("ground_truth_contexts")
                chunk_ids = row.get("chunk_ids")
                if chunk_ids is None:
                    chunk_ids = row.get("reference_chunk_ids")

                samples.append(
                    EvalSample(
                        source_file=path.relative_to(eval_dir).as_posix(),
                        line_number=line_no,
                        user_input=user_input.strip(),
                        reference=str(reference) if reference is not None else None,
                        reference_contexts=_as_string_list(
                            reference_contexts, "reference_contexts"
                        ),
                        reference_chunk_ids=_as_string_list(chunk_ids, "chunk_ids"),
                        persona_name=(
                            str(row["persona_name"])
                            if row.get("persona_name") is not None
                            else None
                        ),
                        query_style=(
                            str(row["query_style"])
                            if row.get("query_style") is not None
                            else None
                        ),
                        query_length=(
                            str(row["query_length"])
                            if row.get("query_length") is not None
                            else None
                        ),
                        synthesizer_name=(
                            str(row["synthesizer_name"])
                            if row.get("synthesizer_name") is not None
                            else None
                        ),
                    )
                )
                if limit and len(samples) >= limit:
                    return samples
    return samples


def build_ragas_record(
    sample: EvalSample, results: list[dict], response: str
) -> dict:
    """构造一条可直接被 RAGAS SingleTurnSample 加载的结果。"""
    record = {
        "user_input": sample.user_input,
        "response": response,
        "retrieved_contexts": [
            WikiRAG.build_eval_context(result) for result in results
        ],
        "reference_contexts": sample.reference_contexts,
        "retrieved_context_ids": [result["chunk_id"] for result in results],
        "reference_context_ids": sample.reference_chunk_ids,
    }
    if sample.reference is not None:
        record["reference"] = sample.reference
    for field in ("persona_name", "query_style", "query_length"):
        value = getattr(sample, field)
        if value:
            record[field] = value
    return record


def describe_retrieved(results: list[dict]) -> list[dict]:
    """记录每条检索结果的来源与排名，便于排查检索问题。"""
    return [
        {
            "rank": rank,
            "chunk_id": result["chunk_id"],
            "title": result["metadata"].get("title", ""),
            "source": result["metadata"].get("source", ""),
            "rrf_score": result["rrf_score"],
            "rerank_score": result.get("rerank_score"),
            "vector_rank": result["vector_rank"],
            "bm25_rank": result["bm25_rank"],
            "distance": result.get("distance"),
            "bm25_score": result.get("bm25_score"),
        }
        for rank, result in enumerate(results, start=1)
    ]


def build_eval_output_paths(output: Path | None) -> tuple[Path, Path, Path]:
    """返回 RAG 结果文件、runs 详情文件和元数据文件的路径。"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if output is None:
        output = RAG_RESULTS_DIR / f"eval_results_{timestamp}.jsonl"
    else:
        output = output.expanduser().resolve()
        if output.is_dir():
            output = output / f"eval_results_{timestamp}.jsonl"
    output.parent.mkdir(parents=True, exist_ok=True)
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    suffix = output.suffix or ".jsonl"
    detail_output = RUNS_DIR / f"{output.stem}_details{suffix}"
    meta_output = RUNS_DIR / f"{output.stem}_meta.json"
    return output, detail_output, meta_output


def run_eval(rag: WikiRAG, args: argparse.Namespace) -> Path:
    """在评测集上逐条检索、生成，并把 RAGAS 兼容结果和详情写入文件。"""
    eval_dir = args.eval_dir.resolve()
    samples = load_eval_samples(eval_dir, args.eval_limit)
    if not samples:
        raise ValueError(f"{eval_dir} 下没有可由 RAGAS 使用的评测样本")

    output, detail_output, meta_output = build_eval_output_paths(args.eval_output)
    total = len(samples)
    print(f"评测集目录：{eval_dir}")
    print(f"共 {total} 条样本，结果文件：{output}")

    completed = 0
    with output.open("w", encoding="utf-8", newline="\n") as result_file, \
            detail_output.open("w", encoding="utf-8", newline="\n") as detail_file:
        for index, sample in enumerate(samples, start=1):
            print(f"[{index}/{total}] {sample.sample_id} ", end="", flush=True)
            try:
                started = time.perf_counter()
                results = rag.retrieve(
                    sample.user_input, top_k=args.top_k, candidate_k=args.candidate_k
                )
                retrieval_seconds = time.perf_counter() - started

                started = time.perf_counter()
                response = rag.generate(sample.user_input, results)
                generation_seconds = time.perf_counter() - started

                result_file.write(
                    json.dumps(
                        build_ragas_record(sample, results, response),
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                result_file.flush()
                detail_file.write(
                    json.dumps(
                        {
                            "sample_id": sample.sample_id,
                            "source_file": sample.source_file,
                            "line_number": sample.line_number,
                            "synthesizer_name": sample.synthesizer_name,
                            "user_input": sample.user_input,
                            "reference": sample.reference,
                            "reference_context_ids": sample.reference_chunk_ids,
                            "retrieved": describe_retrieved(results),
                            "retrieval_seconds": round(retrieval_seconds, 4),
                            "generation_seconds": round(generation_seconds, 4),
                            "response_chars": len(response),
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                detail_file.flush()
            except Exception as exc:
                detail_file.write(
                    json.dumps(
                        {
                            "sample_id": sample.sample_id,
                            "error": f"{type(exc).__name__}: {exc}",
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                detail_file.flush()
                print(f"失败：{exc}", flush=True)
                raise

            completed += 1
            print(
                f"完成（检索 {retrieval_seconds:.2f}s，"
                f"生成 {generation_seconds:.2f}s，回答 {len(response)} 字）",
                flush=True,
            )

    meta_output.write_text(
        json.dumps(
            {
                "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                "eval_dir": str(eval_dir),
                "eval_files": sorted({sample.source_file for sample in samples}),
                "requested_samples": total,
                "completed_samples": completed,
                "result_file": str(output),
                "detail_file": str(detail_output),
                "config": {
                    "chroma_dir": str(rag.chroma_dir),
                    "collection": rag.collection_name,
                    "embed_model_dir": str(rag.embed_model_dir),
                    "rerank_model_dir": str(rag.rerank_model_dir),
                    "generation_model_dir": str(rag.generation_model_dir),
                    "bm25_index": str(rag.bm25_index_path),
                    "device": rag.device,
                    "max_new_tokens": rag.max_new_tokens,
                    "top_k": args.top_k,
                    "candidate_k": args.candidate_k,
                    "eval_limit": args.eval_limit,
                },
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"\n评测完成：{completed}/{total} 条")
    print(f"RAGAS 结果：{output}")
    print(f"检索详情：{detail_output}")
    print(f"本次配置：{meta_output}")

    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="wiki_zh 混合检索 RAG 问答")
    parser.add_argument("-q", "--question", help="单次提问；不提供时进入交互模式")
    parser.add_argument("--chroma-dir", type=Path, default=CHROMA_DIR, help="Chroma 持久化目录")
    parser.add_argument("--collection", default=CHROMA_COLLECTION, help="Chroma 集合名称")
    parser.add_argument("--bm25-index", type=Path, default=BM25_DB_PATH, help="BM25 索引文件")
    parser.add_argument("--embed-model-dir", type=Path, default=EMBED_MODEL_DIR, help="BGE 模型目录")
    parser.add_argument(
        "--rerank-model-dir",
        type=Path,
        default=RERANK_MODEL_DIR,
        help="reranker 模型目录，默认 MODEL_DIR/bge-reranker-v2-m3",
    )
    parser.add_argument("--model-dir", type=Path, help="Qwen 模型目录，默认 MODEL_DIR/Qwen2.5-0.5B-Instruct")
    parser.add_argument(
        "--top-k",
        type=int,
        default=FINAL_K,
        help="reranker 精排后送入提示词的资料数，默认 5",
    )
    parser.add_argument(
        "--candidate-k",
        type=int,
        default=CANDIDATE_K,
        help="RRF 候选池大小（向量召回数与 BM25 返回数），默认 30",
    )
    parser.add_argument("--device", choices=("auto", "mps", "cuda", "cpu"), default="auto")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument(
        "--eval",
        action="store_true",
        help="在评测集上批量测试并记录 RAGAS 结果",
    )
    parser.add_argument(
        "--eval-dir",
        type=Path,
        default=EVAL_DIR,
        help="评测集目录，默认 data/eval（递归读取各子目录中的 JSONL 文件）",
    )
    parser.add_argument(
        "--eval-output",
        type=Path,
        help="RAG 结果 JSONL 文件；默认 results/rag/eval_results_<时间戳>.jsonl",
    )
    parser.add_argument(
        "--eval-limit",
        type=int,
        default=0,
        help="最多评测多少条样本，0 表示全部",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.top_k <= 0 or args.candidate_k < args.top_k:
        raise ValueError("top-k 必须大于 0，且 candidate-k 不能小于 top-k")
    if args.max_new_tokens <= 0:
        raise ValueError("max-new-tokens 必须是正整数")
    if args.eval and args.question:
        raise ValueError("--eval 与 --question 不能同时使用")
    if args.eval_limit < 0:
        raise ValueError("eval-limit 必须大于等于 0")

    rag = WikiRAG(
        chroma_dir=args.chroma_dir.resolve(),
        collection_name=args.collection,
        embed_model_dir=args.embed_model_dir.resolve(),
        rerank_model_dir=args.rerank_model_dir.resolve(),
        generation_model_dir=args.model_dir.resolve() if args.model_dir else None,
        bm25_index_path=args.bm25_index.resolve(),
        device=args.device,
        max_new_tokens=args.max_new_tokens,
    )

    if args.eval:
        run_eval(rag, args)
        return
    if args.question:
        answer(rag, args.question, args)
        return

    print("wiki_zh RAG 问答（输入 exit 退出）")
    while True:
        try:
            question = input("\n问题：").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if question.lower() in {"exit", "quit"}:
            break
        if question:
            answer(rag, question, args)


if __name__ == "__main__":
    main()
