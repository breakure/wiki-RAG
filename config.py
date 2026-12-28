"""项目统一路径配置：模型、数据、索引和结果路径都只在这里维护。

环境变量 MODEL_DIR 指向模型根目录（其中包含 bge-small-zh-v1.5、
bge-reranker-v2-m3 和 Qwen2.5-0.5B-Instruct 三个子目录）；
未设置时默认使用项目上一级的 models 目录。
"""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# 原始数据目录
DATA_DIR = ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
WIKI_DATA_DIR = RAW_DATA_DIR / "wiki_zh"
QA_DATA_DIR = RAW_DATA_DIR / "qa"

# 预处理后的文本块
PROCESSED_DATA_DIR = DATA_DIR / "processed"
CHUNKS_DIR = PROCESSED_DATA_DIR / "chunks"

# 评测集目录
EVAL_DIR = DATA_DIR / "eval"
EVAL_DATASET_PATH = EVAL_DIR / "eval_dataset.jsonl"  # 生成评测集时的输出基名

# 模型目录
MODEL_DIR = Path(os.environ.get("MODEL_DIR", ROOT.parent / "models")).expanduser().resolve()
EMBED_MODEL_DIR = MODEL_DIR / "bge-small-zh-v1.5"
RERANK_MODEL_DIR = MODEL_DIR / "bge-reranker-v2-m3"
QWEN_MODEL_DIR = MODEL_DIR / "Qwen2.5-0.5B-Instruct"

# 索引目录
INDEX_DIR = ROOT / "index"
CHROMA_DIR = INDEX_DIR / "chroma_bge_small"
CHROMA_COLLECTION = "wiki_zh_chunks"
BM25_DB_PATH = INDEX_DIR / "bm25_wiki_zh.sqlite3"

# 结果目录
RESULTS_DIR = ROOT / "results"
RAG_RESULTS_DIR = RESULTS_DIR / "rag"
RAGAS_RESULTS_DIR = RESULTS_DIR / "ragas"
RUNS_DIR = RESULTS_DIR / "runs"
