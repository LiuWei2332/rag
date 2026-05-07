"""
基于 JSON 文件的本地会话消息存储（LangChain BaseChatMessageHistory）。

可与 RunnableWithMessageHistory 等组合使用；当前主流程若改用 LangGraph 检查点，
本模块仍可用于其它需要文件级历史的场景。
"""

from __future__ import annotations

import json
import logging
import os
from typing import Sequence

from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.messages import BaseMessage, message_to_dict, messages_from_dict

logger = logging.getLogger(__name__)


def get_history(session_id: str, storage_path: str = "./chat_history") -> "FileChatMessageHistory":
    """工厂方法：按 session_id 返回文件型聊天历史。"""
    return FileChatMessageHistory(session_id, storage_path)


class FileChatMessageHistory(BaseChatMessageHistory):
    """将多轮消息序列化为 JSON 文件存盘。"""

    def __init__(self, session_id: str, storage_path: str) -> None:
        self.session_id = session_id
        self.storage_path = storage_path
        self.file_path = os.path.join(self.storage_path, self.session_id)

        base_dir = os.path.dirname(self.file_path)
        if base_dir:
            os.makedirs(base_dir, exist_ok=True)

    def add_messages(self, messages: Sequence[BaseMessage]) -> None:
        all_messages = list(self.messages)
        all_messages.extend(messages)

        serialized = [message_to_dict(message) for message in all_messages]

        try:
            with open(self.file_path, "w", encoding="utf-8") as f:
                json.dump(serialized, f, ensure_ascii=False, indent=2)
        except OSError as e:
            logger.error("写入会话历史失败: %s", e)
            raise

    @property
    def messages(self) -> list[BaseMessage]:
        try:
            with open(self.file_path, "r", encoding="utf-8") as f:
                messages_data = json.load(f)
                return messages_from_dict(messages_data)
        except FileNotFoundError:
            return []
        except (json.JSONDecodeError, OSError, TypeError, ValueError) as e:
            logger.warning("读取会话历史失败，将视为空会话: %s", e)
            return []

    def clear(self) -> None:
        try:
            with open(self.file_path, "w", encoding="utf-8") as f:
                json.dump([], f)
        except OSError as e:
            logger.error("清空会话历史失败: %s", e)
            raise
