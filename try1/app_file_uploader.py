"""
基于 Streamlit 的文本知识库上传页：将 .txt 内容写入与主项目共享的 Chroma 向量库。

注意：Streamlit 在页面状态变化时会重新执行脚本，需用 session_state 保留服务实例。
"""

from __future__ import annotations

import time

import streamlit as st

from knowledge_base import KnowledgeBaseService

st.set_page_config(page_title="知识库更新", page_icon="📤")
st.title("知识库更新服务")

uploader_file = st.file_uploader(
    "请上传 TXT 文件",
    type=["txt"],
    accept_multiple_files=False,
)

if "service" not in st.session_state:
    st.session_state["service"] = KnowledgeBaseService()

if uploader_file is not None:
    file_name = uploader_file.name
    file_type = uploader_file.type
    file_size_kb = uploader_file.size / 1024.0

    st.subheader(f"文件名：{file_name}")
    st.write(f"格式：{file_type} | 大小：{file_size_kb:.2f} KB")

    try:
        text = uploader_file.getvalue().decode("utf-8")
    except UnicodeDecodeError:
        st.error("文件解码失败，请使用 UTF-8 编码的 TXT 文件。")
    else:
        with st.spinner("载入知识库中…"):
            time.sleep(1)
            result = st.session_state["service"].upload_by_str(text, file_name)
            st.write(result)
