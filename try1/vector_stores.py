"""
向量库封装：与 knowledge_base 共用同一 Chroma 持久化目录与集合名。
"""

from __future__ import annotations

import logging

import config_data as config
from langchain_chroma import Chroma

logger = logging.getLogger(__name__)


class VectorStoreService:
    """基于 Chroma 的向量存储，用于检索链 / Agent 工具。"""

    def __init__(self, embedding) -> None:
        """
        Args:
            embedding: LangChain Embeddings 实例，需与写入知识库时所用模型一致。
        """
        self.embedding = embedding

        self.vector_store = Chroma(
            collection_name=config.collection_name,
            embedding_function=self.embedding,
            persist_directory=config.persist_directory,
        )

    def get_retriever(self):
        """返回向量检索器（k 由 config.similarity_threshold 指定）。"""
        return self.vector_store.as_retriever(
            search_kwargs={"k": config.similarity_threshold}
        )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    from langchain_community.embeddings import DashScopeEmbeddings

    retriever = VectorStoreService(
        DashScopeEmbeddings(model="text-embedding-v4")
    ).get_retriever()

    res = retriever.invoke("我的体重180斤，尺码推荐")
    print(res)
