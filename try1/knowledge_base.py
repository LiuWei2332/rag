"""
知识库写入：文本切分、MD5 去重、写入 Chroma 向量库。
"""

from __future__ import annotations

import hashlib
import logging
from datetime import datetime
from pathlib import Path

import config_data as config
from langchain_chroma import Chroma
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

logger = logging.getLogger(__name__)


def _ensure_md5_file(path: Path) -> None:
    """若 MD5 记录文件不存在则创建空文件。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.touch()


def check_md5(md5_str: str) -> bool:
    """
    判断内容 MD5 是否已写入过。

    Returns:
        True 表示已处理过；False 表示未见过，可以入库。
    """
    md5_path = Path(config.md5_path)
    if not md5_path.exists():
        _ensure_md5_file(md5_path)
        return False

    try:
        content = md5_path.read_text(encoding="utf-8")
    except OSError as e:
        logger.warning("读取 MD5 文件失败，将视为未处理: %s", e)
        return False

    for line in content.splitlines():
        if line.strip() == md5_str:
            return True
    return False


def save_md5(md5_str: str) -> None:
    """将 MD5 追加写入记录文件。"""
    md5_path = Path(config.md5_path)
    md5_path.parent.mkdir(parents=True, exist_ok=True)
    with md5_path.open("a", encoding="utf-8") as f:
        f.write(md5_str + "\n")


def get_string_md5(input_str: str, encoding: str = "utf-8") -> str:
    """计算字符串的 MD5 十六进制摘要。"""
    md5_obj = hashlib.md5()
    md5_obj.update(input_str.encode(encoding=encoding))
    return md5_obj.hexdigest()


class KnowledgeBaseService:
    """面向业务的知识库写入服务（与原先逻辑一致）。"""

    def __init__(self) -> None:
        Path(config.persist_directory).mkdir(parents=True, exist_ok=True)

        self.chroma = Chroma(
            collection_name=config.collection_name,
            embedding_function=DashScopeEmbeddings(model=config.embedding_model_name),
            persist_directory=config.persist_directory,
        )

        self.spliter = RecursiveCharacterTextSplitter(
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap,
            separators=config.separators,
            length_function=len,
        )

    def upload_by_str(self, data: str, filename: str) -> str:
        """
        将文本切分（若过长）、向量化并写入 Chroma；重复内容按 MD5 跳过。

        Args:
            data: 文件全文。
            filename: 展示用来源名，写入 metadata.source。
        """
        if not data or not data.strip():
            return "[跳过]内容为空"

        md5_hex = get_string_md5(data)

        if check_md5(md5_hex):
            return "[跳过]内容已经存在知识库中"

        if len(data) > config.max_split_char_number:
            knowledge_chunks: list[str] = self.spliter.split_text(data)
        else:
            knowledge_chunks = [data]

        metadata = {
            "source": filename,
            "create_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "operator": "小曹",
        }

        try:
            self.chroma.add_texts(
                knowledge_chunks,
                metadatas=[metadata for _ in knowledge_chunks],
            )
        except Exception as e:
            logger.exception("写入向量库失败")
            return f"[失败]写入向量库异常: {e}"

        save_md5(md5_hex)

        return "[成功]内容已经成功载入向量库"


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    svc = KnowledgeBaseService()
    print(svc.upload_by_str("周杰轮222", "testfile"))
