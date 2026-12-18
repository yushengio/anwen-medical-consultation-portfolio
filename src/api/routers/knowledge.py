# src/api/routers/knowledge.py

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import tempfile
from typing import Literal

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from loguru import logger
from pydantic import BaseModel, ConfigDict, Field
from pymilvus import MilvusClient
from sqlalchemy.ext.asyncio import AsyncSession

from src.agents.context import UserContext
from src.agents.knowledge.access import document_filter
from src.agents.knowledge.doc_ingestion import ensure_knowledge_collection, ingest_file
from src.agents.knowledge.doc_rag import COLLECTION_NAME
from src.agents.knowledge.document_registry import get_registry
from src.agents.knowledge.fusion import Channel, multi_channel_search
from src.core.auth import Principal
from src.core.config import get_settings
from src.core.demo_trace import safe_trace, trace_allowed
from src.core.deps import get_current_user, require_roles
from src.core.llm import get_chat_model, get_embeddings
from src.infra.database import get_db
from src.infra.milvus_client import get_milvus_client_alias
from src.infra.minio_client import upload_file as minio_upload
from src.infra.neo4j_client import get_neo4j_driver
from src.modules.medical.model import Department

settings = get_settings()
router = APIRouter(prefix="/api/v1/knowledge", tags=["knowledge"])
manage_documents = require_roles("operation")
DocumentType = Literal["guideline", "drug_instruction", "sop", "literature"]
DocumentScope = Literal["restricted", "public", "patient", "doctor", "pharmacist", "operation"]


def _get_deps():
    embedding_model = get_embeddings()
    get_milvus_client_alias()
    milvus_client = MilvusClient(
        uri=f"http://{settings.MILVUS_HOST}:{settings.MILVUS_PORT}"
    )
    return embedding_model, milvus_client


class KnowledgeSearch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1, max_length=2000)
    channels: list[Channel] = Field(min_length=1, max_length=3)
    doc_type: DocumentType | Literal[""] = ""
    use_hyde: bool = True


@router.post("/search")
async def search(
    request: KnowledgeSearch,
    user: Principal = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    context = UserContext(user.user_id, "", user.patient_id, user.role, user.department_id)
    embedding, milvus = None, None
    try:
        trace = {} if trace_allowed(user.role) else None
        if "doc_rag" in request.channels and user.role != "operation":
            try:
                embedding, milvus = await asyncio.to_thread(_get_deps)
            except Exception as error:
                logger.warning("文档依赖不可用 | type={}", type(error).__name__)
        reply = await multi_channel_search(
            request.question, get_chat_model("strong"), embedding, milvus,
            get_neo4j_driver() if "graph_rag" in request.channels else None,
            db_session=db, channels=request.channels, access=context,
            doc_type=request.doc_type or None, use_hyde=request.use_hyde, trace=trace,
        )
        response = {"answer": reply}
        if trace is not None:
            response["trace"] = safe_trace(trace)
        return response
    except Exception as error:
        logger.warning("知识查询失败 | type={}", type(error).__name__)
        raise HTTPException(503, "知识服务暂时不可用，请稍后重试") from None
    finally:
        if milvus is not None:
            await asyncio.to_thread(milvus.close)


@router.post("/upload")
async def upload_document(
    file: UploadFile = File(...),
    doc_type: DocumentType = Form(...),
    category: str = Form("通用", max_length=30),
    scope: DocumentScope = Form("restricted"),
    department_id: int = Form(0, ge=0),
    user: Principal = Depends(manage_documents),
    db: AsyncSession = Depends(get_db),
):
    """
    上传文档并导入知识库。
    支持 PDF、Word、TXT 格式。
    """
    if scope == "doctor" and (not department_id or await db.get(Department, department_id) is None):
        raise HTTPException(422, "医生文档需要关联有效科室")
    if scope != "doctor" and department_id:
        raise HTTPException(422, "科室范围仅适用于医生文档")
    allowed_ext = {".pdf", ".docx", ".doc", ".txt", ".md"}
    filename = (file.filename or "").replace(chr(92), "/").rsplit("/", 1)[-1]
    ext = os.path.splitext(filename)[1].lower()
    if ext not in allowed_ext or len(filename.encode("utf-8")) > 256:
        raise HTTPException(400, "文件名过长或文件格式不受支持")

    content = await file.read()

    # 存原始文件到 MinIO
    digest = hashlib.sha256(content).hexdigest()
    minio_key = f"knowledge/{scope}/{department_id}/{doc_type}/{digest}{ext}"
    try:
        await asyncio.to_thread(minio_upload, minio_key, content, file.content_type or "application/octet-stream")
    except Exception as error:
        logger.warning("原始文件上传失败 | type={}", type(error).__name__)

    # 写临时文件供 LlamaIndex 解析
    with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
        tmp.write(content)
        tmp_path = tmp.name

    milvus_client = None
    try:
        embedding_model, milvus_client = await asyncio.to_thread(_get_deps)
        chunk_count = await ingest_file(
            file_path=tmp_path,
            doc_name=filename,
            doc_type=doc_type,
            category=category,
            embedding_model=embedding_model,
            milvus_client=milvus_client,
            acl_role=scope,
            acl_department_id=department_id,
            source_uri=minio_key,
        )
        return {"message": "文档导入完成", "chunks": chunk_count}
    except Exception as error:
        logger.error("文档索引失败 | type={}", type(error).__name__)
        raise HTTPException(500, "服务暂时不可用，请稍后再试") from None
    finally:
        try:
            if milvus_client is not None:
                await asyncio.to_thread(milvus_client.close)
        finally:
            os.unlink(tmp_path)


@router.post("/upload/notify")
async def upload_document_with_notify(
    file: UploadFile = File(...),
    doc_type: DocumentType = Form(...),
    category: str = Form("通用", max_length=30),
    scope: DocumentScope = Form("restricted"),
    department_id: int = Form(0, ge=0),
    user: Principal = Depends(manage_documents),
    db: AsyncSession = Depends(get_db),
):
    """上传文档并导入知识库，同时发送知识更新通知。"""
    result = await upload_document(
        file=file, doc_type=doc_type, category=category, scope=scope, department_id=department_id, user=user, db=db,
    )

    from src.agents.knowledge.notification import notify_doc_update
    try:
        await notify_doc_update(db, file.filename, doc_type, category, action="upload")
    except Exception as e:
        logger.warning("知识更新通知失败 | type={}", type(e).__name__)

    return result


@router.delete("/docs/{doc_name}")
async def delete_document(doc_name: str, user: Principal = Depends(manage_documents)):
    """运营管理人员按文档名删除当前索引中的分块。"""
    milvus_client = None
    try:
        await (await get_registry()).revoke(doc_name)
        _, milvus_client = await asyncio.to_thread(_get_deps)
        await asyncio.to_thread(
            milvus_client.delete,
            collection_name=COLLECTION_NAME,
            filter=f"doc_name == {json.dumps(doc_name, ensure_ascii=False)}",
        )
        return {"message": f"文档 '{doc_name}' 已删除"}
    except Exception as e:
        logger.error("文档删除失败 | type={}", type(e).__name__)
        raise HTTPException(500, "服务暂时不可用，请稍后再试") from None
    finally:
        if milvus_client is not None:
            await asyncio.to_thread(milvus_client.close)


@router.get("/docs")
async def list_documents(user: Principal = Depends(get_current_user)):
    """按账号权限列出知识文档。"""
    access = UserContext(user.user_id, "", user.patient_id, user.role, user.department_id)
    allowed = document_filter(access)
    if allowed is None:
        raise HTTPException(403, "当前账号无此操作权限")
    milvus_client = None
    try:
        _, milvus_client = await asyncio.to_thread(_get_deps)
        await asyncio.to_thread(ensure_knowledge_collection, milvus_client)
        results = await asyncio.to_thread(
            milvus_client.query,
            collection_name=COLLECTION_NAME,
            filter="chunk_index == 0" if user.role == "operation" else f"chunk_index == 0 and {allowed}",
            output_fields=["doc_id", "doc_name", "doc_type", "category"],
            limit=500,
        )
        results = await (await get_registry()).allowed(results)
        docs = [
            {"doc_name": r["doc_name"], "doc_type": r["doc_type"], "category": r["category"]}
            for r in results
        ]
        return {"documents": docs, "total": len(docs)}
    except Exception as e:
        logger.error("文档查询失败 | type={}", type(e).__name__)
        raise HTTPException(500, "服务暂时不可用，请稍后再试") from None
    finally:
        if milvus_client is not None:
            await asyncio.to_thread(milvus_client.close)


# ── 反馈闭环 ─────────────────────────────────────────────────────────────

class FeedbackRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: str
    answer: str
    rating: int
    comment: str = ""
    intent: str = ""
    channels: str = ""


@router.post("/feedback")
async def submit_feedback(
    req: FeedbackRequest,
    user: Principal = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """提交知识问答反馈（点赞/踩）。rating: 1=有用, -1=无用"""
    from src.agents.knowledge.feedback import save_feedback
    feedback_id = await save_feedback(
        db=db, user_id=user.user_id, question=req.question,
        answer=req.answer, rating=req.rating, comment=req.comment,
        intent=req.intent, channels=req.channels,
    )
    return {"feedback_id": feedback_id, "message": "反馈已记录"}


@router.get("/feedback/stats")
async def feedback_stats(db: AsyncSession = Depends(get_db), user: Principal = Depends(manage_documents)):
    """获取知识问答反馈统计。"""
    from src.agents.knowledge.feedback import get_feedback_stats
    return await get_feedback_stats(db)


# ── 知识更新通知 ──────────────────────────────────────────────────────────

@router.get("/notifications")
async def list_notifications(
    category: str = None,
    user: Principal = Depends(manage_documents),
    db: AsyncSession = Depends(get_db),
):
    """获取未读的知识更新通知。"""
    from src.agents.knowledge.notification import get_unread_notifications
    notifications = await get_unread_notifications(db, category=category)
    return {"notifications": notifications, "total": len(notifications)}


class MarkReadRequest(BaseModel):
    ids: list[int]


@router.post("/notifications/read")
async def mark_read(
    req: MarkReadRequest,
    user: Principal = Depends(manage_documents),
    db: AsyncSession = Depends(get_db),
):
    """标记通知为已读。"""
    from src.agents.knowledge.notification import mark_notifications_read
    await mark_notifications_read(db, req.ids)
    return {"message": f"已标记 {len(req.ids)} 条通知为已读"}
