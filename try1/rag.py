"""
RAG 问答服务：使用 LangGraph 预置的 ReAct Agent，将向量检索封装为工具；
会话记忆通过 SqliteCheckpoint 按 thread_id（与 session_id 对齐）持久化。

保留与原 Streamlit 兼容的 `RagService.chain.invoke / stream` 接口。
"""

from __future__ import annotations

import logging
import sqlite3
from importlib import import_module
from typing import Any, Iterator

import config_data as config
from langchain_community.chat_models.tongyi import ChatTongyi
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage, HumanMessage
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent

# SqliteSaver 由独立发行包 `langgraph-checkpoint-sqlite` 挂到 `langgraph.checkpoint.sqlite`。
# 使用 import_module 可避免部分 IDE 将 `sqlite` 判为未解析子包。
try:
    SqliteSaver = import_module("langgraph.checkpoint.sqlite").SqliteSaver
except ModuleNotFoundError as exc:
    raise ModuleNotFoundError(
        "未找到 langgraph.checkpoint.sqlite，请先安装: pip install langgraph-checkpoint-sqlite"
    ) from exc

from vector_stores import VectorStoreService

logger = logging.getLogger(__name__)

AGENT_SYSTEM_PROMPT = """你是专业电商客服助手。
回答商品规格、尺码推荐、洗涤养护等问题时，请先调用工具 search_knowledge_base 检索内部知识库，
再结合检索结果给出简洁、专业的中文回答。
若检索结果为空或与问题无关，请如实说明，并给出通用建议。
不要编造知识库中不存在的数据。"""


def _format_documents(docs: list[Document]) -> str:
    if not docs:
        return "（未检索到相关文档）"
    parts: list[str] = []
    for doc in docs:
        parts.append(
            f"文档片段：{doc.page_content}\n文档元数据：{doc.metadata}\n"
        )
    return "\n".join(parts)


def _extract_messages_from_stream_chunk(chunk: Any) -> list[BaseMessage]:
    """解析 LangGraph `stream_mode='messages'` 下可能出现的嵌套元组结构。"""
    if isinstance(chunk, (AIMessageChunk, AIMessage)):
        return [chunk]
    if isinstance(chunk, tuple):
        if len(chunk) >= 3 and chunk[1] == "messages":
            payload = chunk[2]
            if isinstance(payload, tuple) and payload:
                return [payload[0]] if isinstance(payload[0], BaseMessage) else []
            if isinstance(payload, BaseMessage):
                return [payload]
            return []
        messages: list[BaseMessage] = []
        for item in chunk:
            messages.extend(_extract_messages_from_stream_chunk(item))
        return messages
    return []


def _text_parts_from_ai_chunk(msg: BaseMessage) -> list[str]:
    """从 AIMessageChunk 中取出文本增量片段。"""
    if not isinstance(msg, AIMessageChunk) or not msg.content:
        return []
    content = msg.content
    if isinstance(content, str):
        return [content]
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict):
                t = part.get("text")
                if t:
                    parts.append(str(t))
        return parts
    return []


def _build_search_tool(retriever):
    """将向量检索器封装为 Agent 可调用的工具（闭包捕获 retriever）。"""

    @tool
    def search_knowledge_base(query: str) -> str:
        """根据用户问题检索知识库中的相关文档，用于回答尺码、面料、洗护、颜色等问题。"""
        if not query or not query.strip():
            return "（查询为空）"
        try:
            docs = retriever.invoke(query.strip())
        except Exception as e:
            logger.exception("检索失败")
            return f"检索出错: {e}"
        return _format_documents(docs)

    return search_knowledge_base


class _ChainAdapter:
    """兼容旧代码：`rag.chain.invoke({"input": ...}, session_config)`。"""

    def __init__(self, service: "RagService") -> None:
        self._svc = service

    def invoke(self, input_dict: dict[str, Any], runnable_config: dict[str, Any]) -> str:
        return self._svc.invoke_agent(input_dict, runnable_config)

    def stream(self, input_dict: dict[str, Any], runnable_config: dict[str, Any]) -> Iterator[str]:
        return self._svc.stream_agent(input_dict, runnable_config)


class RagService:
    """基于 LangGraph ReAct Agent 的 RAG 服务。"""

    def __init__(self) -> None:
        self.vector_service = VectorStoreService(
            embedding=DashScopeEmbeddings(model=config.embedding_model_name)
        )
        retriever = self.vector_service.get_retriever()
        tools = [_build_search_tool(retriever)]

        self.chat_model = ChatTongyi(model=config.chat_model_name)

        self._checkpoint_conn = sqlite3.connect(
            config.checkpoint_db_path,
            check_same_thread=False,
        )
        self.checkpointer = SqliteSaver(self._checkpoint_conn)

        self.graph = create_react_agent(
            self.chat_model,
            tools,
            prompt=AGENT_SYSTEM_PROMPT,
            checkpointer=self.checkpointer,
        )

        self.chain = _ChainAdapter(self)

    def close(self) -> None:
        """释放 SQLite 连接（如在 FastAPI lifespan 中调用）。"""
        try:
            self._checkpoint_conn.close()
        except Exception as e:
            logger.debug("关闭 checkpoint 连接: %s", e)

    @staticmethod
    def _thread_config(runnable_config: dict[str, Any]) -> dict[str, Any]:
        conf = runnable_config.get("configurable") or {}
        session_id = conf.get("session_id", config.DEFAULT_SESSION_ID)
        return {"configurable": {"thread_id": session_id}}

    def invoke_agent(
        self,
        input_dict: dict[str, Any],
        runnable_config: dict[str, Any],
    ) -> str:
        user_text = input_dict.get("input", "")
        if not str(user_text).strip():
            return ""

        cfg = self._thread_config(runnable_config)
        state = self.graph.invoke(
            {"messages": [HumanMessage(content=str(user_text))]},
            config=cfg,
        )
        messages = state.get("messages") or []
        if not messages:
            return ""

        for m in reversed(messages):
            if not isinstance(m, AIMessage) or not m.content:
                continue
            c = m.content
            if isinstance(c, str):
                return c
            if isinstance(c, list):
                out: list[str] = []
                for p in c:
                    if isinstance(p, str):
                        out.append(p)
                    elif isinstance(p, dict) and p.get("text"):
                        out.append(str(p["text"]))
                return "".join(out)
            return str(c)
        return ""

    def stream_agent(
        self,
        input_dict: dict[str, Any],
        runnable_config: dict[str, Any],
    ) -> Iterator[str]:
        """流式输出模型回复片段（字符串迭代器，供 Streamlit write_stream 使用）。"""
        user_text = input_dict.get("input", "")
        if not str(user_text).strip():
            yield from ()
            return

        cfg = self._thread_config(runnable_config)
        input_state = {"messages": [HumanMessage(content=str(user_text))]}

        emitted = False
        try:
            stream_iter = self.graph.stream(
                input_state,
                config=cfg,
                stream_mode="messages",
            )
            for chunk in stream_iter:
                for msg in _extract_messages_from_stream_chunk(chunk):
                    if isinstance(msg, AIMessageChunk):
                        for piece in _text_parts_from_ai_chunk(msg):
                            emitted = True
                            yield piece
        except Exception as e:
            logger.exception("流式生成失败，回退为一次性生成: %s", e)
            text = self.invoke_agent(input_dict, runnable_config)
            if text:
                emitted = True
                yield text
            return

        if not emitted:
            text = self.invoke_agent(input_dict, runnable_config)
            if text:
                yield text


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    session_cfg = {
        "configurable": {
            "session_id": "user_001",
        }
    }
    svc = RagService()
    try:
        out = svc.chain.invoke({"input": "针织毛衣如何保养？"}, session_cfg)
        print(out)
    finally:
        svc.close()
