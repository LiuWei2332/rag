"""
HTTP API 服务：提供 /api/chat 流式问答等（供网页端、小程序或本项目的 Streamlit 界面调用）。

启动示例：
    uvicorn server:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import json
import logging
import os
from contextlib import asynccontextmanager
from typing import Annotated

import config_data as config
from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from starlette import status

from knowledge_base import KnowledgeBaseService
from rag import RagService

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def _parse_cors_origins(raw: str) -> tuple[list[str], bool]:
    raw = raw.strip()
    if raw == "*":
        return ["*"], False
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    return (parts if parts else ["*"]), True


@asynccontextmanager
async def lifespan(fastapi_app: FastAPI):
    fastapi_app.state.rag = RagService()
    fastapi_app.state.kb = KnowledgeBaseService()
    logger.info("RAG 与知识库服务已初始化")
    yield
    try:
        fastapi_app.state.rag.close()
    except Exception as e:
        logger.debug("关闭 RAG: %s", e)
    logger.info("服务已关闭")


app = FastAPI(
    title="智能问答 API",
    version="1.0.0",
    lifespan=lifespan,
    docs_url=None,
    redoc_url=None,
)

_origins, _allow_credentials = _parse_cors_origins(config.CORS_ORIGINS_RAW)
app.add_middleware(
    CORSMiddleware,
    allow_origins=_origins,
    allow_credentials=_allow_credentials,
    allow_methods=["*"],
    allow_headers=["*"],
    # 便于浏览器/H5 读取 SSE 相关响应头（小程序主要依赖 HTTPS + 合法域名）
    expose_headers=["Cache-Control", "Connection", "X-Accel-Buffering"],
)


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1)
    session_id: str | None = Field(default=None)


def get_rag(request: Request) -> RagService:
    return request.app.state.rag


def get_kb(request: Request) -> KnowledgeBaseService:
    return request.app.state.kb


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/chat")
def chat(
    body: ChatRequest,
    rag: Annotated[RagService, Depends(get_rag)],
):
    sid = body.session_id or config.DEFAULT_SESSION_ID
    session_cfg = {"configurable": {"session_id": sid}}

    def sse_generator():
        try:
            stream = rag.chain.stream({"input": body.message}, session_cfg)
            for chunk in stream:
                payload: dict = {"content": chunk}
                yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
            yield f"data: {json.dumps({'done': True}, ensure_ascii=False)}\n\n"
        except Exception as e:
            logger.exception("问答流式生成失败")
            err = {"error": str(e)}
            yield f"data: {json.dumps(err, ensure_ascii=False)}\n\n"

    return StreamingResponse(
        sse_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/api/upload", include_in_schema=False)
async def upload_file(
    kb: Annotated[KnowledgeBaseService, Depends(get_kb)],
    file: UploadFile = File(...),
):
    if not file.filename or not file.filename.lower().endswith(".txt"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="仅支持 .txt 文件",
        )
    raw = await file.read()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="文件需为 UTF-8 编码",
        ) from e

    result = kb.upload_by_str(text, file.filename)
    return {"detail": result, "filename": file.filename}


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("RAG_API_PORT", "8000"))
    uvicorn.run("server:app", host="0.0.0.0", port=port, reload=False)
