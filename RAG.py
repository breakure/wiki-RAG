"""Small-to-big RAG over the Doupo Cangqiong parent/child chunks."""

import argparse
import json
import logging
from pathlib import Path

import numpy as np


WORKSPACE_DIR = Path(__file__).resolve().parents[1]
PROJECTS_DIR = Path(__file__).resolve().parents[2]
VECTORSTORE_DIR = WORKSPACE_DIR / "vectorstore" / "doupo_bge_small"
EMBED_MODEL_DIR = PROJECTS_DIR / "models" / "bge-small-zh-v1.5"
GENERATION_MODEL_DIR = PROJECTS_DIR / "pretrain_models" / "Qwen2.5-0.5B-Instruct"
TOP_K = 10
FINAL_TOP_K = 5

QUERY_EXPANSIONS = {
    "绝招": ("斗技", "招式", "绝技", "秘技"),
    "绝技": ("斗技", "招式", "绝招", "秘技"),
    "妻子": ("夫人", "妻妾", "配偶", "伴侣"),
    "老婆": ("夫人", "妻妾", "配偶", "伴侣"),
    "妻妾": ("妻子", "夫人", "配偶", "伴侣"),
    "功法": ("修炼功法", "心法"),
}

SYSTEM_PROMPT = """你是一个基于《斗破苍穹》原文资料回答问题的助手。
请严格遵守以下规则：
1. 只根据用户提供的【检索资料】回答，不要编造资料中没有的情节或信息。
2. 如果资料不足以回答，请明确说明“检索到的资料不足以回答这个问题”。
3. 回答使用简体中文，尽量清楚、简洁；涉及剧情细节时标注对应资料编号。"""
DIRECT_SYSTEM_PROMPT = """你是一个中文助手。请不借助外部检索资料，仅根据模型自身知识回答问题。
如果不确定，请明确说明；请用简体中文简洁作答。"""

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


def load_jsonl(path: Path) -> list[dict]:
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


def bm25_analyzer(text: str) -> list[str]:
    """Create Chinese character bi-/trigrams and whole ASCII terms for BM25."""
    import re

    runs = re.findall(r"[\u3400-\u9fff]+|[a-z0-9]+", text.lower())
    terms = []
    for run in runs:
        if "\u3400" <= run[0] <= "\u9fff":
            for n in (2, 3):
                terms.extend(run[i:i + n] for i in range(len(run) - n + 1))
        else:
            terms.append(run)
    return terms


def prepare_bm25_query(question: str) -> str:
    """Remove common question wording so BM25 emphasizes entities and key phrases."""
    import re

    question = re.sub(
        r"叫什么名字|叫什么|是什么|名字|什么|如何|怎么|谁|请问|告诉我",
        " ",
        question,
    )
    return re.sub(r"[的了是有吗呢啊吧]", " ", question)


def expand_query_variants(question: str) -> list[str]:
    """Keep the original question and add one normalized, synonym-expanded query."""
    import re

    question = question.strip()
    if not question:
        raise ValueError("问题不能为空")

    terms = []
    for term, synonyms in QUERY_EXPANSIONS.items():
        if term in question:
            terms.extend(synonyms)

    if not terms:
        return [question]

    normalized_query = re.sub(
        r"[^\u3400-\u9fffA-Za-z0-9]+",
        " ",
        prepare_bm25_query(question),
    ).strip()
    expanded_terms = list(dict.fromkeys(
        term for term in terms if term not in normalized_query
    ))
    expanded_query = " ".join(
        part for part in (normalized_query, *expanded_terms) if part
    )
    if expanded_query == question:
        return [question]
    return [question, expanded_query]


def select_device(requested_device: str) -> str:
    import torch

    if requested_device != "auto":
        if requested_device == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("当前 PyTorch 环境没有可用的 MPS 设备，请改用 --device cpu")
        if requested_device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("当前 PyTorch 环境没有可用的 CUDA 设备，请改用 --device cpu")
        return requested_device

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class NovelRAG:
    def __init__(
        self,
        vectorstore_dir: Path = VECTORSTORE_DIR,
        embedding_model_dir: Path = EMBED_MODEL_DIR,
        generation_model_dir: Path = GENERATION_MODEL_DIR,
        device: str = "auto",
        max_new_tokens: int = 512,
    ):
        self.device = select_device(device)
        self.max_new_tokens = max_new_tokens

        index_path = vectorstore_dir / "index.faiss"
        chunks_path = vectorstore_dir / "chunks.jsonl"
        parents_path = vectorstore_dir / "parents.jsonl"
        for path in (index_path, chunks_path, parents_path):
            if not path.is_file():
                raise FileNotFoundError(f"找不到向量库文件：{path}；请先运行 build_index.py")
        for path in (embedding_model_dir, generation_model_dir):
            if not path.is_dir():
                raise FileNotFoundError(f"找不到本地模型目录：{path}")

        try:
            from sentence_transformers import SentenceTransformer
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise ImportError(
                "缺少 sentence-transformers、PyTorch 或 transformers，请先安装相应依赖"
            ) from exc
        try:
            import faiss
        except ImportError as exc:
            raise ImportError("缺少 FAISS，请安装：pip install faiss-cpu") from exc
        # Avoid FAISS multi-thread crashes when used alongside PyTorch on macOS.
        faiss.omp_set_num_threads(1)

        self.index = faiss.read_index(str(index_path))
        self.chunks = load_jsonl(chunks_path)
        parent_rows = load_jsonl(parents_path)
        self.parents = {row["parent_id"]: row for row in parent_rows}
        if self.index.ntotal != len(self.chunks):
            raise ValueError(
                f"向量数与 chunks 元数据数量不一致："
                f"{self.index.ntotal} != {len(self.chunks)}"
            )
        if not self.chunks:
            raise ValueError("向量库中没有可检索的子块")

        self._build_bm25_index()

        logger.info("加载 BGE 模型：%s（device=%s）", embedding_model_dir, self.device)
        self.embedding_model = SentenceTransformer(
            str(embedding_model_dir),
            device=self.device,
        )

        logger.info("加载生成模型：%s（device=%s）", generation_model_dir, self.device)
        self.tokenizer = AutoTokenizer.from_pretrained(
            str(generation_model_dir),
            local_files_only=True,
        )
        model_dtype = torch.float16 if self.device in ("mps", "cuda") else torch.float32
        self.generation_model = AutoModelForCausalLM.from_pretrained(
            str(generation_model_dir),
            dtype=model_dtype,
            local_files_only=True,
        ).to(self.device)
        self.generation_model.eval()

    def _build_bm25_index(self) -> None:
        try:
            from sklearn.feature_extraction.text import CountVectorizer
        except ImportError as exc:
            raise ImportError("BM25 需要 scikit-learn，请安装：pip install scikit-learn") from exc

        self.bm25_vectorizer = CountVectorizer(
            analyzer=bm25_analyzer,
            dtype=np.float32,
        )
        documents = [row["content"] for row in self.chunks]
        self.bm25_matrix = self.bm25_vectorizer.fit_transform(documents).tocsr()
        self.bm25_postings = self.bm25_matrix.tocsc()
        self.bm25_doc_lengths = np.asarray(
            self.bm25_matrix.sum(axis=1), dtype=np.float32
        ).ravel()
        self.bm25_average_length = float(self.bm25_doc_lengths.mean())
        document_frequency = np.bincount(
            self.bm25_matrix.indices,
            minlength=self.bm25_matrix.shape[1],
        ).astype(np.float32)
        document_count = len(documents)
        self.bm25_idf = np.log1p(
            (document_count - document_frequency + 0.5)
            / (document_frequency + 0.5)
        )
        logger.info("BM25 索引完成：%s 个子块", document_count)

    def retrieve_vector(self, question: str, top_k: int = TOP_K) -> list[dict]:
        if not question.strip():
            raise ValueError("问题不能为空")
        if top_k <= 0:
            raise ValueError("top_k 必须是正整数")

        query_vector = self.embedding_model.encode(
            [question],
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        query_vector = np.ascontiguousarray(query_vector, dtype=np.float32)
        if query_vector.shape[1] != self.index.d:
            raise ValueError(
                f"查询向量维度与索引不一致：{query_vector.shape[1]} != {self.index.d}"
            )

        scores, indices = self.index.search(query_vector, min(top_k, self.index.ntotal))
        results = []
        for score, index_position in zip(scores[0], indices[0]):
            if index_position < 0:
                continue
            child = self.chunks[int(index_position)]
            parent_id = child.get("parent_id")
            parent = self.parents.get(parent_id)
            if parent is None:
                raise ValueError(f"子块 {child.get('chunk_id')} 找不到父块 {parent_id}")
            results.append({
                "score": float(score),
                "child": child,
                "parent": parent,
            })

        if not results:
            raise RuntimeError("向量检索没有返回结果")
        return results

    def retrieve_bm25(self, question: str, top_k: int = TOP_K) -> list[dict]:
        if not question.strip():
            raise ValueError("问题不能为空")
        if top_k <= 0:
            raise ValueError("top_k 必须是正整数")

        query = self.bm25_vectorizer.transform(
            [prepare_bm25_query(question)]
        ).tocoo()
        scores = np.zeros(len(self.chunks), dtype=np.float32)
        k1, b = 1.5, 0.75
        average_length = max(self.bm25_average_length, 1.0)

        for term_id, query_frequency in zip(query.col, query.data):
            start = self.bm25_postings.indptr[term_id]
            end = self.bm25_postings.indptr[term_id + 1]
            document_ids = self.bm25_postings.indices[start:end]
            term_frequencies = self.bm25_postings.data[start:end]
            document_lengths = self.bm25_doc_lengths[document_ids]
            denominator = term_frequencies + k1 * (
                1 - b + b * document_lengths / average_length
            )
            scores[document_ids] += (
                query_frequency
                * self.bm25_idf[term_id]
                * term_frequencies
                * (k1 + 1)
                / denominator
            )

        matched_ids = np.flatnonzero(scores > 0)
        if matched_ids.size == 0:
            return []
        count = min(top_k, matched_ids.size)
        if count < matched_ids.size:
            candidate_ids = matched_ids[
                np.argpartition(scores[matched_ids], -count)[-count:]
            ]
        else:
            candidate_ids = matched_ids
        candidate_ids = candidate_ids[np.argsort(scores[candidate_ids])[::-1]]

        results = []
        for index_position in candidate_ids:
            child = self.chunks[int(index_position)]
            parent_id = child.get("parent_id")
            parent = self.parents.get(parent_id)
            if parent is None:
                raise ValueError(f"子块 {child.get('chunk_id')} 找不到父块 {parent_id}")
            results.append({
                "score": float(scores[index_position]),
                "child": child,
                "parent": parent,
            })
        return results

    @staticmethod
    def fuse_results(
        vector_results: list[dict],
        bm25_results: list[dict],
        top_k: int = FINAL_TOP_K,
        rrf_k: int = 60,
    ) -> list[dict]:
        """Combine incomparable vector/BM25 scores using reciprocal-rank fusion."""
        fused = {}
        for method, results in (
            ("vector", vector_results),
            ("bm25", bm25_results),
        ):
            for rank, result in enumerate(results, start=1):
                chunk_id = result["child"]["chunk_id"]
                entry = fused.setdefault(chunk_id, {
                    "child": result["child"],
                    "parent": result["parent"],
                    "fusion_score": 0.0,
                    "vector_rank": None,
                    "bm25_rank": None,
                    "vector_score": None,
                    "bm25_score": None,
                })
                entry[f"{method}_rank"] = rank
                entry[f"{method}_score"] = result["score"]
                entry["fusion_score"] += 1.0 / (rrf_k + rank)

        return sorted(
            fused.values(),
            key=lambda result: result["fusion_score"],
            reverse=True,
        )[:top_k]

    @staticmethod
    def fuse_query_variants(
        result_lists: list[list[dict]],
        top_k: int = FINAL_TOP_K,
        rrf_k: int = 60,
    ) -> list[dict]:
        """Fuse rankings from the original and expanded versions of one retriever."""
        fused = {}
        for results in result_lists:
            for rank, result in enumerate(results, start=1):
                chunk_id = result["child"]["chunk_id"]
                entry = fused.setdefault(chunk_id, {
                    "child": result["child"],
                    "parent": result["parent"],
                    "score": 0.0,
                })
                entry["score"] += 1.0 / (rrf_k + rank)

        return sorted(
            fused.values(),
            key=lambda result: result["score"],
            reverse=True,
        )[:top_k]

    def retrieve(self, question: str) -> tuple[list[dict], list[dict], list[dict]]:
        query_variants = expand_query_variants(question)
        if len(query_variants) > 1:
            logger.info("查询扩展：%s", " | ".join(query_variants[1:]))

        vector_result_lists = [
            self.retrieve_vector(query, top_k=TOP_K)
            for query in query_variants
        ]
        bm25_result_lists = [
            self.retrieve_bm25(query, top_k=TOP_K)
            for query in query_variants
        ]
        vector_results = self.fuse_query_variants(
            vector_result_lists,
            top_k=FINAL_TOP_K,
        )
        bm25_results = self.fuse_query_variants(
            bm25_result_lists,
            top_k=FINAL_TOP_K,
        )
        final_results = self.fuse_results(
            vector_results,
            bm25_results,
            top_k=FINAL_TOP_K,
        )
        return vector_results, bm25_results, final_results

    @staticmethod
    def build_context(results: list[dict]) -> str:
        """Expand child hits to unique parent text for small-to-big retrieval."""
        sections = []
        cited_parents = set()
        for result in results:
            parent = result["parent"]
            parent_id = parent["parent_id"]
            if parent_id in cited_parents:
                continue
            cited_parents.add(parent_id)
            metadata = parent.get("metadata") or {}
            chapter = metadata.get("chapter") or "未分章"
            sections.append(
                f"【资料{len(sections) + 1}｜{chapter}】\n{parent['content']}"
            )
        return "\n\n".join(sections)

    def _generate_text(self, system_prompt: str, user_prompt: str) -> str:
        import torch

        prompt = self.tokenizer.apply_chat_template(
            [
                {"role": "system", "content": system_prompt},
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
        answer_ids = output_ids[0, prompt_length:]
        return self.tokenizer.decode(answer_ids, skip_special_tokens=True).strip()

    def generate_direct(self, question: str) -> str:
        return self._generate_text(DIRECT_SYSTEM_PROMPT, question)

    def generate_with_context(self, question: str, results: list[dict]) -> str:
        context = self.build_context(results)
        user_prompt = (
            f"【检索资料】\n{context}\n\n"
            f"【问题】\n{question}\n\n"
            "请依据检索资料回答。"
        )
        return self._generate_text(SYSTEM_PROMPT, user_prompt)

    def compare(
        self, question: str
    ) -> tuple[str, str, list[dict], list[dict], list[dict]]:
        if not question.strip():
            raise ValueError("问题不能为空")
        direct_answer = self.generate_direct(question)
        vector_results, bm25_results, final_results = self.retrieve(question)
        rag_answer = self.generate_with_context(question, final_results)
        return direct_answer, rag_answer, vector_results, bm25_results, final_results


def print_hits(title: str, results: list[dict], score_label: str) -> None:
    print(f"\n【{title}】")
    if not results:
        print("没有匹配结果")
        return
    for rank, result in enumerate(results, start=1):
        child = result["child"]
        chapter = (child.get("metadata") or {}).get("chapter", "未分章")
        if score_label == "RRF":
            score = (
                f"RRF={result['fusion_score']:.4f} "
                f"vector_rank={result['vector_rank']} "
                f"bm25_rank={result['bm25_rank']}"
            )
        elif score_label.endswith("RRF"):
            score = f"{score_label}={result['score']:.4f}"
        else:
            score = f"{score_label}={result['score']:.4f}"
        print(
            f"{rank}. {score} chapter={chapter} "
            f"chunk_id={child.get('chunk_id')} "
            f"parent_id={child.get('parent_id')}"
        )


def print_comparison(
    question: str,
    direct_answer: str,
    rag_answer: str,
    vector_results: list[dict],
    bm25_results: list[dict],
    final_results: list[dict],
) -> None:
    print(f"\n问题：{question}\n")
    print("【大模型直接回答】")
    print(direct_answer or "（模型未生成文本）")
    print("\n【RAG 增强回答】")
    print(rag_answer or "（模型未生成文本）")
    print_hits("向量检索（原问题+扩展查询）Top-5", vector_results, "向量RRF")
    print_hits("BM25 检索（原问题+扩展查询）Top-5", bm25_results, "BM25-RRF")
    print_hits("融合后最终 Top-5", final_results, "RRF")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="基于斗破苍穹本地资料的 RAG 问答")
    parser.add_argument("-q", "--question", help="单次提问；不提供时进入交互模式")
    parser.add_argument("--device", choices=("auto", "mps", "cuda", "cpu"), default="auto")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.max_new_tokens <= 0:
        raise ValueError("max-new-tokens 必须是正整数")
    rag = NovelRAG(device=args.device, max_new_tokens=args.max_new_tokens)

    if args.question:
        direct_answer, rag_answer, vector_results, bm25_results, final_results = (
            rag.compare(args.question)
        )
        print_comparison(
            args.question,
            direct_answer,
            rag_answer,
            vector_results,
            bm25_results,
            final_results,
        )
        return

    print("斗破苍穹 RAG 问答（输入 exit 退出）")
    while True:
        try:
            question = input("\n问题：").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if question.lower() in {"exit", "quit"}:
            break
        if not question:
            continue
        direct_answer, rag_answer, vector_results, bm25_results, final_results = (
            rag.compare(question)
        )
        print_comparison(
            question,
            direct_answer,
            rag_answer,
            vector_results,
            bm25_results,
            final_results,
        )


if __name__ == "__main__":
    main()