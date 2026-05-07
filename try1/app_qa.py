"""
基于 Streamlit 的问答界面（与知识库 RAG 服务联调）。

Streamlit 会在用户与控件交互时重新跑完整脚本，会话状态放在 st.session_state 中。
"""

from __future__ import annotations

import streamlit as st

import config_data as config
from rag import RagService

st.set_page_config(page_title="智能客服", page_icon="💬")
st.title("智能客服")
st.divider()

if "message" not in st.session_state:
    st.session_state["message"] = [
        {"role": "assistant", "content": "你好，有什么可以帮助你？"}
    ]

if "rag" not in st.session_state:
    st.session_state["rag"] = RagService()

for message in st.session_state["message"]:
    st.chat_message(message["role"]).write(message["content"])

prompt = st.chat_input("请输入你的问题…")

if prompt:
    st.chat_message("user").write(prompt)
    st.session_state["message"].append({"role": "user", "content": prompt})

    ai_res_list: list[str] = []
    with st.spinner("AI 思考中…"):
        res_stream = st.session_state["rag"].chain.stream(
            {"input": prompt},
            config.session_config,
        )

        def capture(gen, cache: list[str]):
            for chunk in gen:
                cache.append(chunk)
                yield chunk

        st.chat_message("assistant").write_stream(
            capture(res_stream, ai_res_list)
        )
        st.session_state["message"].append(
            {"role": "assistant", "content": "".join(ai_res_list)}
        )
