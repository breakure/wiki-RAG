"""使用 ragas 原生接口和 DeepSeek Flash API 生成中文评测集。

从 data/processed/chunks 中抽样文本块，调用 DeepSeek API 生成问题、参考答案和
参考上下文，结果保存为 JSONL。API key 通过环境变量 DEEPSEEK_API_KEY 提供。

输出按问题种类写入 data/eval 下对应子目录（默认相对 --output 基名加后缀）：
    single -> single/*_single.jsonl
    multi_specific -> multi_specific/*_multi_specific.jsonl
    multi_abstract -> multi_abstract/*_multi_abstract.jsonl
每条样本额外记录 chunk_ids，即参考上下文对应的原始文本块 chunk_id。

覆盖模式与断点续跑：
    --target-coverage 0.05 时按 --max-chunks 分批循环生成，直到输出里已覆盖的唯一
    chunk_id 达到当前语料分片的 5%。每批生成完立即追加写入各自的种类文件；再次运行
    会读取已有输出里的 chunk_ids，跳过已覆盖的文本块继续跑，中断后直接重跑即可续上。
    单批模式（--target-coverage 0）同样跳过已覆盖块；想从头生成请加 --reset。
    多机/多进程并行时用 --shard-index/--shard-count 切分语料，各分片使用独立的
    --output 基名（覆盖率按当前分片的文本块总数计算）。

用法：
    python generate.py --size 10
    python generate.py --size 100 --max-chunks 100 --workers 4
    python generate.py --size 20 --distribution "single=1.0"
    python generate.py --target-coverage 0.05 --max-chunks 5000 --distribution "single=1.0" --workers 16
    python generate.py --shard-index 0 --shard-count 4 --output data/eval/shard0.jsonl \
        --target-coverage 0.05 --max-chunks 5000 --distribution "single=1.0"
"""

import argparse
import json
import logging
import math
import os
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ragas.testset.transforms.base import RelationshipBuilder

from config import CHUNKS_DIR, EMBED_MODEL_DIR, EVAL_DATASET_PATH

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "deepseek-flash"
DEFAULT_BASE_URL = "https://api.deepseek.com"
DEFAULT_DISTRIBUTION = "single=0.4,multi_specific=0.3,multi_abstract=0.3"

# ragas 样本里 synthesizer_name 与问题种类的对应关系
TYPE_BY_SYNTHESIZER_NAME = {
    "single_hop_specific_query_synthesizer": "single",
    "multi_hop_specific_query_synthesizer": "multi_specific",
    "multi_hop_abstract_query_synthesizer": "multi_abstract",
}
QUESTION_TYPES = ("single", "multi_specific", "multi_abstract")
MULTI_HOP_TYPES = ("multi_specific", "multi_abstract")
# 多跳样本的参考上下文带 "<1-hop>\n\n" 这类前缀，需要还原成原始文本
HOP_PREFIX = re.compile(r"^<\d+-hop>\s*")
LLM_CONTEXT = (
    "请始终使用简体中文生成问题、参考答案、摘要、主题、实体和人设描述。"
    "问题要自然、具体，答案必须能从给定的文本块中找到依据。"
)


@dataclass
class EntityOverlapBuilder(RelationshipBuilder):
    """用实体重叠构建多跳关系，替代依赖 rapidfuzz 的默认实现。"""

    property_name: str = "entities"
    new_property_name: str = "overlap_score"
    threshold: float = 0.1

    @staticmethod
    def entities(node) -> set[str]:
        values = node.get_property("entities") or []
        return {value.lower() for value in values if isinstance(value, str)}

    async def transform(self, kg):
        from ragas.testset.graph import Relationship

        relationships = []
        nodes = kg.nodes
        for index, node_a in enumerate(nodes):
            entities_a = self.entities(node_a)
            if not entities_a:
                continue
            for node_b in nodes[index + 1:]:
                entities_b = self.entities(node_b)
                shared = sorted(entities_a & entities_b)
                if not shared:
                    continue
                score = len(shared) / max(1, min(len(entities_a), len(entities_b)))
                if score < self.threshold:
                    continue
                relationships.append(
                    Relationship(
                        source=node_a,
                        target=node_b,
                        type="entities_overlap",
                        properties={
                            self.new_property_name: score,
                            "overlapped_items": [(item, item) for item in shared],
                        },
                        bidirectional=True,
                    )
                )
        return relationships


def make_transforms(llm, embeddings, build_relationships: bool = True):
    """构造转换流程；只生成单跳问题时可以跳过关系构建，省掉 O(节点数²) 的开销。

    单个文本块的 LLM 抽取可能被上游内容审核拦截（如 DeepSeek 返回 content_filter
    和空内容），导致结构化输出校验失败。这里给 Summary/Themes/NER 三个抽取器各包
    一层：失败时把该节点标记为失败并写入空属性，后续步骤跳过该节点，避免整批中断。
    """
    from pydantic import ValidationError
    from ragas.testset.graph import NodeType
    from ragas.testset.transforms import (
        CosineSimilarityBuilder,
        CustomNodeFilter,
        EmbeddingExtractor,
        Parallel,
        SummaryExtractor,
    )
    from ragas.testset.transforms.extractors.llm_based import (
        NERExtractor,
        ThemesExtractor,
    )

    try:
        from instructor.core import InstructorRetryException
    except ImportError:  # 兼容旧版本 instructor
        from instructor.exceptions import InstructorRetryException

    failed_property = "extraction_failed"

    class SafeExtractorMixin:
        """LLM 抽取失败时写空属性并标记节点，避免单块失败拖垮整批。"""

        empty_value = ""

        async def extract(self, node):
            try:
                return await super().extract(node)
            except (InstructorRetryException, ValidationError) as exc:
                logger.warning(
                    "节点 %s 的 %s 抽取失败（可能被内容审核拦截），已置为空属性并跳过：%s",
                    node.id,
                    self.property_name,
                    exc,
                )
                if not node.get_property(failed_property):
                    node.add_property(failed_property, True)
                return self.property_name, self.empty_value

    class SafeSummaryExtractor(SafeExtractorMixin, SummaryExtractor):
        empty_value = ""

    class SafeThemesExtractor(SafeExtractorMixin, ThemesExtractor):
        empty_value = []

    class SafeNERExtractor(SafeExtractorMixin, NERExtractor):
        empty_value = []

    def is_chunk(node):
        return node.type == NodeType.CHUNK

    def is_healthy_chunk(node):
        return is_chunk(node) and not node.get_property(failed_property)

    transforms = [
        SafeSummaryExtractor(llm=llm, filter_nodes=is_chunk),
        CustomNodeFilter(llm=llm, filter_nodes=is_chunk),
        Parallel(
            EmbeddingExtractor(
                embedding_model=embeddings,
                property_name="summary_embedding",
                embed_property_name="summary",
                filter_nodes=is_healthy_chunk,
            ),
            SafeThemesExtractor(llm=llm, filter_nodes=is_healthy_chunk),
            SafeNERExtractor(llm=llm, filter_nodes=is_healthy_chunk),
        ),
    ]
    if build_relationships:
        transforms.append(
            Parallel(
                CosineSimilarityBuilder(
                    property_name="summary_embedding",
                    new_property_name="summary_similarity",
                    threshold=0.7,
                    filter_nodes=is_healthy_chunk,
                ),
                EntityOverlapBuilder(filter_nodes=is_healthy_chunk),
            )
        )
    return transforms


def parse_distribution(text: str, llm, context: str) -> list[tuple[Any, float]]:
    from ragas.testset.synthesizers import (
        MultiHopAbstractQuerySynthesizer,
        MultiHopSpecificQuerySynthesizer,
        SingleHopSpecificQuerySynthesizer,
    )

    synthesizers = {
        "single": SingleHopSpecificQuerySynthesizer,
        "multi_specific": MultiHopSpecificQuerySynthesizer,
        "multi_abstract": MultiHopAbstractQuerySynthesizer,
    }
    distribution = []
    for part in text.split(","):
        name, separator, raw_weight = part.strip().partition("=")
        if not separator or name not in synthesizers:
            raise ValueError(
                f"无效的分布项：{part}，可选 single、multi_specific、multi_abstract"
            )
        weight = float(raw_weight)
        if weight <= 0:
            raise ValueError("分布权重必须大于 0")
        distribution.append(
            (synthesizers[name](llm=llm, llm_context=context), weight)
        )
    total = sum(weight for _, weight in distribution)
    return [(item, weight / total) for item, weight in distribution]


def list_chunk_files(chunks_dir: Path) -> list[Path]:
    files = sorted(chunks_dir.rglob("*.jsonl"))
    if not files:
        raise FileNotFoundError(f"{chunks_dir} 下没有 jsonl 分块文件")
    return files


def count_shard_chunks(files: list[Path], shard_index: int, shard_count: int) -> int:
    """统计当前分片包含的文本块数量（不解析 JSON，只数非空行）。"""
    index = 0
    count = 0
    for path in files:
        with path.open(encoding="utf-8") as file:
            for line in file:
                if not line.strip():
                    continue
                if index % shard_count == shard_index:
                    count += 1
                index += 1
    return count


def iter_shard_rows(files: list[Path], shard_index: int, shard_count: int):
    """按文件顺序遍历当前分片的文本块；非本分片的行不解析 JSON。"""
    index = 0
    for path in files:
        with path.open(encoding="utf-8") as file:
            for line in file:
                if not line.strip():
                    continue
                current = index
                index += 1
                if current % shard_count != shard_index:
                    continue
                yield json.loads(line)


def select_batch(
    files: list[Path],
    covered: set[str],
    shard_index: int,
    shard_count: int,
    limit: int,
    seed: int,
    min_chars: int,
) -> tuple[list[dict], int]:
    """从未覆盖的文本块中随机抽取最多 limit 个。

    返回 (选中的文本块, 本分片剩余可生成文本块数)。蓄水池抽样只占 O(limit) 内存，
    相同 seed 与相同已覆盖集合下结果确定；跨批不重叠由 covered 保证。
    """
    rng = random.Random(seed)
    reservoir: list[dict] = []
    eligible = 0
    for row in iter_shard_rows(files, shard_index, shard_count):
        chunk_id = str(row.get("chunk_id", ""))
        if not chunk_id or chunk_id in covered:
            continue
        if len(str(row.get("content", "")).strip()) < min_chars:
            continue
        eligible += 1
        if len(reservoir) < limit:
            reservoir.append(row)
        else:
            slot = rng.randrange(eligible)
            if slot < limit:
                reservoir[slot] = row
    rng.shuffle(reservoir)
    return reservoir, eligible


def strip_hop_prefix(context: str) -> str:
    """去掉多跳上下文开头的 "<1-hop>" 标记，还原成原始文本块内容。"""
    return HOP_PREFIX.sub("", context, count=1).strip()


def build_content_index(rows: list[dict]) -> dict[str, str]:
    """建立 文本块内容 -> chunk_id 的映射。"""
    index: dict[str, str] = {}
    for row in rows:
        content = str(row.get("content", "")).strip()
        if not content:
            continue
        chunk_id = str(row.get("chunk_id", ""))
        if content in index and index[content] != chunk_id:
            print(f"警告：存在内容相同但 chunk_id 不同的文本块，保留 {index[content]}")
            continue
        index[content] = chunk_id
    return index


def match_chunk_id(context: str, content_index: dict[str, str]) -> str:
    """把参考上下文匹配回原始 chunk_id，匹配不到返回空串。"""
    content = strip_hop_prefix(context)
    if content in content_index:
        return content_index[content]
    for raw, chunk_id in content_index.items():
        if content and (content in raw or raw in content):
            return chunk_id
    return ""


def attach_chunk_ids(samples: list[dict], content_index: dict[str, str]) -> None:
    """在每条样本上补充参考上下文对应的原始 chunk_id 列表。"""
    for sample in samples:
        chunk_ids: list[str] = []
        for context in sample.get("reference_contexts") or []:
            chunk_id = match_chunk_id(str(context), content_index)
            if not chunk_id:
                print(f"警告：无法匹配参考上下文对应的 chunk_id：{str(context)[:40]!r}")
            chunk_ids.append(chunk_id)
        sample["chunk_ids"] = chunk_ids


def split_by_type(samples: list[dict]) -> dict[str, list[dict]]:
    """按问题种类把样本分组。"""
    groups: dict[str, list[dict]] = {kind: [] for kind in QUESTION_TYPES}
    for sample in samples:
        name = sample.get("synthesizer_name", "")
        kind = TYPE_BY_SYNTHESIZER_NAME.get(name, "other")
        groups.setdefault(kind, []).append(sample)
    return groups


def split_output_path(base: Path, kind: str) -> Path:
    """按问题种类写入子目录，例如 data/eval/single/eval_dataset_single.jsonl。"""
    return base.parent / kind / f"{base.stem}_{kind}{base.suffix}"


def output_paths(base: Path) -> dict[str, Path]:
    """输出基名对应的各问题种类文件路径。"""
    return {kind: split_output_path(base, kind) for kind in (*QUESTION_TYPES, "other")}


def load_covered_chunk_ids(paths: list[Path]) -> set[str]:
    """读取已有输出中已覆盖的 chunk_id，用于断点续跑与跳过已覆盖块。"""
    covered: set[str] = set()
    for path in paths:
        if not path.exists():
            continue
        with path.open(encoding="utf-8") as file:
            for line in file:
                if not line.strip():
                    continue
                try:
                    sample = json.loads(line)
                except json.JSONDecodeError:
                    # 中断时可能在末尾留下半行，忽略即可
                    continue
                for chunk_id in sample.get("chunk_ids") or []:
                    if chunk_id:
                        covered.add(str(chunk_id))
    return covered


def append_jsonl(path: Path, samples: list[dict]) -> None:
    """追加写入；文件末尾不是换行时先补换行，避免与中断留下的半行粘连。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    needs_newline = False
    if path.exists() and path.stat().st_size > 0:
        with path.open("rb") as file:
            file.seek(-1, os.SEEK_END)
            needs_newline = file.read(1) != b"\n"
    with path.open("a", encoding="utf-8", newline="\n") as file:
        if needs_newline:
            file.write("\n")
        for sample in samples:
            file.write(json.dumps(sample, ensure_ascii=False) + "\n")


def filter_available_distribution(
    distribution: list[tuple[Any, float]], knowledge_graph, llm
) -> list[tuple[Any, float]]:
    """只保留当前知识图谱中真的能生成问题的类型，避免没有关系时 ragas 直接报错。"""
    from ragas.testset.synthesizers import SingleHopSpecificQuerySynthesizer

    available = []
    for synthesizer, weight in distribution:
        try:
            has_clusters = bool(synthesizer.get_node_clusters(knowledge_graph))
        except Exception:
            has_clusters = False
        if has_clusters:
            available.append((synthesizer, weight))
        else:
            print(f"跳过 {synthesizer.name}：当前文本块中没有可用的问题关系")
    if not available:
        print("当前文本块无法构建多跳关系，退回单跳问题生成")
        return [(SingleHopSpecificQuerySynthesizer(llm=llm, llm_context=LLM_CONTEXT), 1.0)]
    total_weight = sum(weight for _, weight in available)
    return [(syn, weight / total_weight) for syn, weight in available]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="使用 ragas + DeepSeek Flash 生成中文评测集")
    parser.add_argument(
        "--size",
        type=int,
        default=None,
        help="每批生成评测样本数量；默认单批模式 10 条，覆盖模式等于 --max-chunks",
    )
    parser.add_argument(
        "--max-chunks",
        type=int,
        default=30,
        help="参与生成的文本块数量（覆盖模式下为每批抽取的文本块数量）",
    )
    parser.add_argument("--min-chars", type=int, default=80, help="文本块最少字符数")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--chunks-dir", type=Path, default=CHUNKS_DIR, help="分块目录")
    parser.add_argument(
        "--output",
        type=Path,
        default=EVAL_DATASET_PATH,
        help="评测集输出基名，按问题种类写入 <类型>/<基名>_<类型>.jsonl 子目录",
    )
    parser.add_argument(
        "--distribution",
        default=DEFAULT_DISTRIBUTION,
        help='问题类型分布，如 "single=0.4,multi_specific=0.3,multi_abstract=0.3"',
    )
    parser.add_argument(
        "--target-coverage",
        type=float,
        default=0.0,
        help="目标覆盖率（0~1），如 0.05；大于 0 时按批循环到达到目标，0 表示只跑一批",
    )
    parser.add_argument(
        "--shard-count",
        type=int,
        default=1,
        help="语料分片总数，用于多机/多进程并行；默认 1 表示不切分",
    )
    parser.add_argument(
        "--shard-index",
        type=int,
        default=0,
        help="当前分片编号，取值 0 ~ shard-count-1；默认 0",
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="清空该输出基名对应的种类文件后从头生成（默认跳过已有输出中已覆盖的文本块）",
    )
    parser.add_argument("--model", default=DEFAULT_MODEL, help="DeepSeek 模型名，默认 deepseek-flash")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL, help="DeepSeek API 地址")
    parser.add_argument("--max-tokens", type=int, default=2048, help="单次模型调用最大 token 数")
    parser.add_argument("--workers", type=int, default=1, help="API 并发数")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.max_chunks <= 0 or args.workers <= 0:
        raise ValueError("max-chunks 和 workers 必须是正整数")
    if args.size is not None and args.size <= 0:
        raise ValueError("size 必须是正整数")
    if not 0.0 <= args.target_coverage <= 1.0:
        raise ValueError("target-coverage 必须在 0 到 1 之间")
    if args.shard_count <= 0 or not 0 <= args.shard_index < args.shard_count:
        raise ValueError("shard-count 必须是正整数，shard-index 必须在 0 到 shard-count-1 之间")
    if args.min_chars < 0 or args.max_tokens <= 0:
        raise ValueError("min-chars 必须大于等于 0，max-tokens 必须是正整数")

    api_key = os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        raise SystemExit("请先设置环境变量 DEEPSEEK_API_KEY")

    chunks_dir = args.chunks_dir.resolve()
    files = list_chunk_files(chunks_dir)
    shard_total = count_shard_chunks(files, args.shard_index, args.shard_count)
    if shard_total == 0:
        raise ValueError("当前分片没有文本块，请检查 --shard-index/--shard-count")

    base = args.output.resolve()
    paths = output_paths(base)
    if args.reset:
        for path in paths.values():
            if path.exists():
                path.unlink()
    covered = load_covered_chunk_ids(list(paths.values()))

    size = args.size
    if size is None:
        size = args.max_chunks if args.target_coverage > 0 else 10
    target_chunks = (
        math.ceil(args.target_coverage * shard_total) if args.target_coverage > 0 else 0
    )

    print(
        f"语料分片 {args.shard_index}/{args.shard_count}：共 {shard_total} 个文本块；"
        f"已覆盖 {len(covered)} 个（{len(covered) / shard_total:.2%}）"
    )
    if target_chunks:
        print(f"目标覆盖 {target_chunks} 个文本块（{args.target_coverage:.2%}）")
    if target_chunks and len(covered) >= target_chunks:
        print("已达到目标覆盖率，无需继续生成")
        return

    from openai import OpenAI
    from ragas.embeddings import HuggingFaceEmbeddings
    from ragas.llms import llm_factory
    from ragas.run_config import RunConfig
    from ragas.testset import TestsetGenerator
    from ragas.testset.graph import KnowledgeGraph, Node, NodeType
    from ragas.testset.persona import Persona
    from ragas.testset.transforms import apply_transforms

    client = OpenAI(api_key=api_key, base_url=args.base_url)
    # DeepSeek Flash 默认开启 thinking，会让结构化提取请求非常慢；评测集生成不需要思考过程
    llm = llm_factory(
        args.model,
        client=client,
        max_tokens=args.max_tokens,
        extra_body={"thinking": {"type": "disabled"}},
    )
    # 编码放在 CPU，避免多个并发任务同时使用 MPS 导致崩溃
    embeddings = HuggingFaceEmbeddings(model=str(EMBED_MODEL_DIR), device="cpu")
    # 让 ragas 走异步接口，避免 “Using sync embedding model in async context” 警告
    embeddings.is_async = True
    generator = TestsetGenerator(
        llm=llm,
        embedding_model=embeddings,
        llm_context=LLM_CONTEXT,
    )
    generator.persona_list = [
        Persona(name="大学生", role_description="正在学习各学科基础知识，常提问概念和定义。"),
        Persona(name="研究人员", role_description="关注学科发展、历史、方法和概念之间的联系。"),
        Persona(name="普通读者", role_description="对百科知识感兴趣，喜欢提出通识性问题。"),
    ]

    distribution = parse_distribution(args.distribution, llm, LLM_CONTEXT)
    need_multi_hop = any(
        TYPE_BY_SYNTHESIZER_NAME.get(synthesizer.name) in MULTI_HOP_TYPES
        for synthesizer, _ in distribution
    )
    print(
        "转换流程：含多跳关系构建"
        if need_multi_hop
        else "转换流程：仅单跳（跳过关系构建）"
    )
    if args.target_coverage > 0:
        max_cover_per_batch = size * (2 if need_multi_hop else 1)
        if max_cover_per_batch < args.max_chunks:
            print(
                f"提示：每批样本最多覆盖 {max_cover_per_batch} 个文本块，小于 "
                f"max-chunks={args.max_chunks}，抽中的部分文本块不会出题"
            )

    run_config = RunConfig(
        max_workers=args.workers,
        max_retries=3,
        timeout=300,
        seed=args.seed,
    )

    batch_index = 0
    while True:
        if target_chunks and len(covered) >= target_chunks:
            break
        batch_index += 1
        rows, remaining = select_batch(
            files,
            covered,
            args.shard_index,
            args.shard_count,
            args.max_chunks,
            args.seed,
            args.min_chars,
        )
        if not rows:
            print("当前分片已没有未覆盖的可用文本块，结束")
            break
        print(
            f"批次 {batch_index}：抽取 {len(rows)} 个文本块"
            f"（本分片剩余可生成文本块 {remaining} 个），目标样本 {size} 条",
            flush=True,
        )

        nodes = [
            Node(
                type=NodeType.CHUNK,
                properties={
                    "page_content": row["content"],
                    "document_metadata": {
                        "chunk_id": row.get("chunk_id", ""),
                        "source": row.get("source", ""),
                        "title": row.get("title", ""),
                    },
                },
            )
            for row in rows
        ]
        knowledge_graph = KnowledgeGraph(nodes=nodes)
        apply_transforms(
            knowledge_graph,
            make_transforms(llm, embeddings, build_relationships=need_multi_hop),
            run_config=run_config,
        )
        generator.knowledge_graph = knowledge_graph
        available = filter_available_distribution(distribution, knowledge_graph, llm)

        testset = generator.generate(
            testset_size=size,
            query_distribution=available,
            run_config=run_config,
            raise_exceptions=True,
        )
        samples = testset.to_list()
        if not samples:
            raise RuntimeError("没有生成任何评测样本")

        # 把参考上下文还原回原始文本块，补充 chunk_id
        attach_chunk_ids(samples, build_content_index(rows))

        groups = split_by_type(samples)
        new_ids: set[str] = set()
        for kind, items in groups.items():
            if not items:
                continue
            append_jsonl(paths[kind], items)
            new_ids.update(
                chunk_id
                for sample in items
                for chunk_id in sample.get("chunk_ids") or []
                if chunk_id
            )
            print(f"  {kind}: {len(items)} 条 -> {paths[kind]}")
        added = len(new_ids - covered)
        covered |= new_ids
        print(
            f"批次 {batch_index} 完成：新增覆盖 {added} 个文本块，累计 "
            f"{len(covered)}/{shard_total}（{len(covered) / shard_total:.2%}）",
            flush=True,
        )

        if args.target_coverage <= 0:
            break
        if added == 0:
            print("警告：本批次没有新增覆盖的 chunk_id，停止以免空转")
            break

    if target_chunks:
        state = (
            "已达到目标覆盖率"
            if len(covered) >= target_chunks
            else "未达到目标覆盖率（可用文本块已耗尽）"
        )
        print(
            f"完成：{state}，累计覆盖 {len(covered)}/{shard_total}"
            f"（{len(covered) / shard_total:.2%}）"
        )
    else:
        print(
            f"完成：累计覆盖 {len(covered)}/{shard_total}"
            f"（{len(covered) / shard_total:.2%}）"
        )


if __name__ == "__main__":
    main()
