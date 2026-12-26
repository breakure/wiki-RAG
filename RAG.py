"""基于 wiki_zh 的 RAG：Chroma 向量检索 + 全量 BM25 检索 + 本地 Qwen 生成。"""

import argparse
import logging
from pathlib import Path

from build_bm25 import BM25Index
from config import (
    BM25_DB_PATH,
    CHROMA_COLLECTION,
    CHROMA_DIR,
    EMBED_MODEL_DIR,
    QWEN_MODEL_DIR,
)

CANDIDATE_K = 30  # 向量召回数，同时也是 BM25 返回数
FINAL_K = 5       # 最终送入提示词的资料数

SYSTEM_PROMPT = """你是一个基于维基百科资料回答问题的助手。
请遵守以下规则：
1. 只根据【检索资料】回答，不要编造资料中没有的信息。
2. 如果资料不足以回答，请明确说明“检索到的资料不足以回答这个问题”。
3. 使用简体中文，简洁作答，并标注引用的资料编号。"""

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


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
        generation_model_dir: Path | None = None,
        bm25_index_path: Path = BM25_DB_PATH,
        device: str = "auto",
        max_new_tokens: int = 512,
    ):
        if not chroma_dir.is_dir():
            raise FileNotFoundError(f"找不到 Chroma 目录：{chroma_dir}；请先运行 build_vector.py")
        if not embed_model_dir.is_dir():
            raise FileNotFoundError(f"找不到本地 BGE 模型目录：{embed_model_dir}")
        generation_model_dir = generation_model_dir or QWEN_MODEL_DIR
        print(f"使用生成模型目录：{generation_model_dir}")
        if not generation_model_dir.is_dir():
            raise FileNotFoundError(
                f"找不到生成模型目录：{generation_model_dir}；"
                "请检查环境变量 MODEL_DIR（模型根目录）或使用 --model-dir 指定 Qwen 目录"
            )

        self.bm25 = BM25Index(bm25_index_path)

        try:
            import chromadb
            import torch
            from sentence_transformers import SentenceTransformer
            from transformers import AutoModelForCausalLM, AutoTokenizer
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

        logger.info("加载生成模型：%s（device=%s）", generation_model_dir, self.device)
        self.tokenizer = AutoTokenizer.from_pretrained(
            str(generation_model_dir), local_files_only=True
        )
        model_dtype = torch.float16 if self.device in ("mps", "cuda") else torch.float32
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
        top_k: int = FINAL_K,
        rrf_k: int = 60,
    ) -> list[dict]:
        """用 RRF 融合向量排名和 BM25 排名。"""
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

    def retrieve(self, query: str, top_k: int = FINAL_K, candidate_k: int = CANDIDATE_K) -> list[dict]:
        if not query.strip():
            raise ValueError("问题不能为空")
        vector_results = self.search_vector(query, candidate_k)
        # BM25 在 build_bm25.py 预计算的索引中检索全部文本块
        bm25_results = self.bm25.search(query, candidate_k)
        return self.fuse(vector_results, bm25_results, top_k)

    @staticmethod
    def build_context(results: list[dict]) -> str:
        sections = []
        for index, result in enumerate(results, start=1):
            title = result["metadata"].get("title") or "未命名"
            sections.append(f"【资料{index}｜{title}】\n{result['content']}")
        return "\n\n".join(sections)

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
            f"vector_rank={result['vector_rank']} "
            f"bm25_rank={result['bm25_rank']}"
        )


def answer(rag: WikiRAG, question: str, args: argparse.Namespace) -> None:
    results = rag.retrieve(question, top_k=args.top_k, candidate_k=args.candidate_k)
    print_results(results)
    print("\n【回答】")
    print(rag.generate(question, results) or "（模型未生成文本）")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="wiki_zh 混合检索 RAG 问答")
    parser.add_argument("-q", "--question", help="单次提问；不提供时进入交互模式")
    parser.add_argument("--chroma-dir", type=Path, default=CHROMA_DIR, help="Chroma 持久化目录")
    parser.add_argument("--collection", default=CHROMA_COLLECTION, help="Chroma 集合名称")
    parser.add_argument("--bm25-index", type=Path, default=BM25_DB_PATH, help="BM25 索引文件")
    parser.add_argument("--embed-model-dir", type=Path, default=EMBED_MODEL_DIR, help="BGE 模型目录")
    parser.add_argument("--model-dir", type=Path, help="Qwen 模型目录，默认 MODEL_DIR/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--top-k", type=int, default=FINAL_K, help="送入提示词的资料数，默认 5")
    parser.add_argument("--candidate-k", type=int, default=CANDIDATE_K, help="向量召回数与 BM25 返回数，默认 30")
    parser.add_argument("--device", choices=("auto", "mps", "cuda", "cpu"), default="auto")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.top_k <= 0 or args.candidate_k < args.top_k:
        raise ValueError("top-k 必须大于 0，且 candidate-k 不能小于 top-k")
    if args.max_new_tokens <= 0:
        raise ValueError("max-new-tokens 必须是正整数")

    rag = WikiRAG(
        chroma_dir=args.chroma_dir.resolve(),
        collection_name=args.collection,
        embed_model_dir=args.embed_model_dir.resolve(),
        generation_model_dir=args.model_dir.resolve() if args.model_dir else None,
        bm25_index_path=args.bm25_index.resolve(),
        device=args.device,
        max_new_tokens=args.max_new_tokens,
    )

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
