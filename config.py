"""项目统一路径配置：模型、数据、索引路径都只在这里维护。

环境变量 MODEL_DIR 指向模型根目录（其中包含 bge-small-zh-v1.5 和
Qwen2.5-0.5B-Instruct 两个子目录）；未设置时默认使用项目上一级的 models 目录。
"""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# 数据目录
DATA_DIR = ROOT / "data"
WIKI_DATA_DIR = DATA_DIR / "wiki_zh"
CHUNKS_DIR = DATA_DIR / "chunks"

# 评测集目录
EVAL_DIR = DATA_DIR / "eval"
EVAL_DATASET_PATH = EVAL_DIR / "eval_dataset.jsonl"

# 模型目录
MODEL_DIR = Path(os.environ.get("MODEL_DIR", ROOT.parent / "models")).expanduser().resolve()
EMBED_MODEL_DIR = MODEL_DIR / "bge-small-zh-v1.5"
QWEN_MODEL_DIR = MODEL_DIR / "Qwen2.5-0.5B-Instruct"

# 索引目录
INDEX_DIR = ROOT / "index"
CHROMA_DIR = INDEX_DIR / "chroma_bge_small"
CHROMA_COLLECTION = "wiki_zh_chunks"
BM25_DB_PATH = INDEX_DIR / "bm25_wiki_zh.sqlite3"
