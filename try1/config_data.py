"""
项目全局配置：路径、模型名、Chunk 参数、会话默认值。

支持通过环境变量覆盖敏感项与路径（便于部署），未设置时保持与原先默认一致。
"""

from __future__ import annotations

import os
from pathlib import Path

# --- 环境变量（可选）---
# 阿里云 DashScope API Key，用于通义嵌入与对话模型（也可在代码外设置 os.environ）
DASHSCOPE_API_KEY = os.environ.get("DASHSCOPE_API_KEY", "")

# --- 路径（相对项目工作目录）---
DATA_DIR = Path(os.environ.get("RAG_DATA_DIR", "."))
MD5_RECORD_PATH = DATA_DIR / os.environ.get("RAG_MD5_FILE", "md5.text")

# Chroma 向量库
COLLECTION_NAME = os.environ.get("RAG_CHROMA_COLLECTION", "rag")
PERSIST_DIRECTORY = str(DATA_DIR / os.environ.get("RAG_CHROMA_DIR", "chroma_db"))

# LangGraph 会话检查点（按 thread_id / session_id 持久化多轮对话）
CHECKPOINT_DB_PATH = str(DATA_DIR / os.environ.get("RAG_CHECKPOINT_DB", "agent_checkpoints.sqlite"))

# --- 文本切分 ---
CHUNK_SIZE = int(os.environ.get("RAG_CHUNK_SIZE", "1000"))
CHUNK_OVERLAP = int(os.environ.get("RAG_CHUNK_OVERLAP", "100"))
SEPARATORS = ["\n\n", "\n", ".", "!", "?", "。", "！", "？", " ", ""]
# 短于此字符数则不强制 split，整段入库
MAX_SPLIT_CHAR_NUMBER = int(os.environ.get("RAG_MAX_SPLIT_CHARS", "1000"))

# --- 向量检索：传给 retriever 的 k（历史变量名保留别名）---
SIMILARITY_THRESHOLD = int(os.environ.get("RAG_RETRIEVAL_TOP_K", "1"))

# --- 模型名称 ---
EMBEDDING_MODEL_NAME = os.environ.get("RAG_EMBEDDING_MODEL", "text-embedding-v4")
CHAT_MODEL_NAME = os.environ.get("RAG_CHAT_MODEL", "qwen3-max")

# --- 默认 Streamlit / 本地调试用的会话配置（与 LangGraph 中 thread_id 一致）---
DEFAULT_SESSION_ID = os.environ.get("RAG_DEFAULT_SESSION_ID", "user_001")

SESSION_CONFIG = {
    "configurable": {
        "session_id": DEFAULT_SESSION_ID,
    }
}

# --- FastAPI CORS（逗号分隔，或 "*" 允许任意来源）---
CORS_ORIGINS_RAW = os.environ.get("RAG_CORS_ORIGINS", "*")

# --- 兼容旧模块中的小写命名（import config_data as config）---
md5_path = str(MD5_RECORD_PATH)
collection_name = COLLECTION_NAME
persist_directory = PERSIST_DIRECTORY
chunk_size = CHUNK_SIZE
chunk_overlap = CHUNK_OVERLAP
separators = SEPARATORS
max_split_char_number = MAX_SPLIT_CHAR_NUMBER
similarity_threshold = SIMILARITY_THRESHOLD
embedding_model_name = EMBEDDING_MODEL_NAME
chat_model_name = CHAT_MODEL_NAME
session_config = SESSION_CONFIG
checkpoint_db_path = CHECKPOINT_DB_PATH
