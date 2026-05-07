"""
智能问答 · Streamlit 对话界面。

通过 HTTP 调用本仓库提供的 /api/chat（默认 http://127.0.0.1:8000），请先启动 API 服务：

    uvicorn server:app --host 0.0.0.0 --port 8000

再运行本页面：

    streamlit run main.py

本地默认请求 http://127.0.0.1:8000。

线上：设置 RAG_DEPLOY_ENV=production（或 RAG_ENV=production）且设置 RAG_RENDER_API_BASE
为你的 Render FastAPI 根地址（https://xxx.onrender.com，勿带末尾斜杠）。

任意环境也可用 RAG_API_BASE 一次性覆盖上述逻辑。
"""

from __future__ import annotations

import json
import os
import uuid
from collections.abc import Iterator
from typing import Any

import httpx
import streamlit as st

LOCAL_API_BASE = "http://127.0.0.1:8000"


def _resolve_rag_api_base() -> str:
    """
    解析 Streamlit 调用的 FastAPI 根地址（勿以斜杠结尾）。

    - 显式 RAG_API_BASE：最高优先级（任意环境均可覆盖）。
    - 线上：RAG_DEPLOY_ENV / RAG_ENV 为 production|prod|online|render 之一，
      且设置了 RAG_RENDER_API_BASE（或兼容别名 RAG_PRODUCTION_API_BASE）时使用公网地址。
    - 默认：本地 127.0.0.1:8000。
    """
    explicit = (os.environ.get("RAG_API_BASE") or "").strip()
    if explicit:
        return explicit.rstrip("/")

    deploy = (
        os.environ.get("RAG_DEPLOY_ENV") or os.environ.get("RAG_ENV") or ""
    ).strip().lower()
    if deploy in ("production", "prod", "online", "render"):
        remote = (
            os.environ.get("RAG_RENDER_API_BASE")
            or os.environ.get("RAG_PRODUCTION_API_BASE")
            or ""
        ).strip()
        if remote:
            return remote.rstrip("/")

    return LOCAL_API_BASE


DEFAULT_API_BASE = _resolve_rag_api_base()


def _sse_content_chunks(response: httpx.Response) -> Iterator[str]:
    """解析 /api/chat 返回的 SSE，依次产出正文片段。"""
    buf = ""
    for piece in response.iter_text():
        buf += piece
        while "\n\n" in buf:
            frame, buf = buf.split("\n\n", 1)
            for line in frame.splitlines():
                line = line.strip()
                if not line.startswith("data:"):
                    continue
                raw = line[5:].strip()
                if not raw:
                    continue
                try:
                    data: dict[str, Any] = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                if data.get("done"):
                    return
                if "error" in data:
                    raise RuntimeError(str(data["error"]))
                c = data.get("content")
                if c:
                    yield str(c)
    # 残余单行（无结尾换行）
    for line in buf.splitlines():
        line = line.strip()
        if line.startswith("data:"):
            raw = line[5:].strip()
            if raw:
                try:
                    data = json.loads(raw)
                    if data.get("done"):
                        return
                    if "error" in data:
                        raise RuntimeError(str(data["error"]))
                    c = data.get("content")
                    if c:
                        yield str(c)
                except json.JSONDecodeError:
                    pass


def _stream_answer(prompt: str, session_id: str, api_base: str) -> Iterator[str]:
    url = f"{api_base.rstrip('/')}/api/chat"
    payload = {"message": prompt, "session_id": session_id}
    with httpx.Client(timeout=None) as client:
        with client.stream(
            "POST",
            url,
            json=payload,
            headers={"Accept": "text/event-stream"},
        ) as resp:
            resp.raise_for_status()
            yield from _sse_content_chunks(resp)


st.set_page_config(page_title="智能问答", page_icon="💬", layout="centered")

st.markdown(
    """
    <style>
    /* 顶部留白与标题风格 */
    .block-container { padding-top: 1.5rem; max-width: 800px; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("智能问答")
st.divider()

if "messages" not in st.session_state:
    st.session_state["messages"] = [
        {"role": "assistant", "content": "你好，有什么可以帮助你？"}
    ]

if "chat_session_id" not in st.session_state:
    st.session_state["chat_session_id"] = str(uuid.uuid4())

api_base = DEFAULT_API_BASE

for msg in st.session_state["messages"]:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

prompt = st.chat_input("请输入你的问题…")

if prompt:
    st.session_state["messages"].append({"role": "user", "content": prompt})

    with st.chat_message("user"):
        st.markdown(prompt)

    ai_parts: list[str] = []

    def capture(gen: Iterator[str], cache: list[str]) -> Iterator[str]:
        for s in gen:
            cache.append(s)
            yield s

    with st.chat_message("assistant"):
        try:
            stream_it = _stream_answer(
                prompt,
                st.session_state["chat_session_id"],
                api_base,
            )
            st.write_stream(capture(stream_it, ai_parts))
        except httpx.ConnectError:
            st.error(
                "无法连接到问答服务。请先在本机启动 API："
                "在项目目录执行 uvicorn server:app --host 0.0.0.0 --port 8000"
            )
            ai_parts.clear()
        except httpx.HTTPStatusError as e:
            st.error(f"服务返回错误（{e.response.status_code}），请稍后重试。")
            ai_parts.clear()
        except Exception as e:
            st.error(str(e))
            ai_parts.clear()

    if ai_parts:
        st.session_state["messages"].append(
            {"role": "assistant", "content": "".join(ai_parts)}
        )
