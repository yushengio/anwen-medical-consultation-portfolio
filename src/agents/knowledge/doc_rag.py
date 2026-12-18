# src/agents/knowledge/doc_rag.py

from __future__ import annotations

import asyncio

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from loguru import logger
from pymilvus import AnnSearchRequest, MilvusClient, RRFRanker

from src.agents.context import UserContext
from src.agents.knowledge.access import document_filter
from src.agents.knowledge.doc_ingestion import COLLECTION_NAME
from src.agents.knowledge.document_registry import get_registry
from src.agents.knowledge.evidence import answer_from_evidence, doc_evidence, evidence_message

OUTPUT_FIELDS = ["doc_id", "doc_name", "doc_type", "page_number", "chunk_index", "text",
                 "source_uri", "parent_id", "parent_text"]


async def search_docs_raw(
    question: str,
    embedding_model: Embeddings,
    milvus_client: MilvusClient,
    top_k: int = 20,
    rerank_top_k: int = 5,
    doc_type: str | None = None,
    llm: BaseChatModel | None = None,
    use_hyde: bool = False,
    *,
    access: UserContext | None = None,
    collection_name: str = COLLECTION_NAME,
    use_hybrid: bool = True,
    use_rerank: bool = True,
    rewrite: bool = False,
) -> list[dict]:
    """
    文档向量检索，返回原始检索结果列表。
    支持 HyDE 增强检索和 Reranker 精排。
    """
    filter_expr = document_filter(access, doc_type)
    if filter_expr is None:
        return []
    query = question
    if rewrite and llm is not None:
        from src.agents.knowledge.query_rewriter import rewrite_query
        result = await rewrite_query(question, llm, access.role)
        query = result["queries"][0]
    if use_hyde and llm is not None:
        from src.agents.knowledge.hyde import generate_hyde_embedding
        query_vec = await generate_hyde_embedding(query, llm, embedding_model)
    else:
        query_vec = await embedding_model.aembed_query(query)

    try:
        if use_hybrid:
            requests = [
                AnnSearchRequest([query_vec], "embedding", {"metric_type": "COSINE"}, top_k, expr=filter_expr),
                AnnSearchRequest([query], "sparse_embedding", {"metric_type": "BM25"}, top_k, expr=filter_expr),
            ]
            results = await asyncio.to_thread(
                milvus_client.hybrid_search, collection_name=collection_name, reqs=requests,
                ranker=RRFRanker(), limit=top_k, output_fields=OUTPUT_FIELDS, timeout=10,
            )
        else:
            results = await asyncio.to_thread(
                milvus_client.search, collection_name=collection_name, data=[query_vec],
                anns_field="embedding", limit=top_k, output_fields=OUTPUT_FIELDS,
                search_params={"metric_type": "COSINE"}, filter=filter_expr, timeout=10,
            )
    except Exception as error:
        logger.warning("文档检索失败 | type={}", type(error).__name__)
        raise RuntimeError("文档检索暂不可用") from error

    if not results or not results[0]:
        return []

    hits = [
        {**hit["entity"], "score": hit.get("distance", 0.0)}
        for hit in results[0]
    ]
    # 存储先按角色/科室过滤，再用跨集合版本闸门拒绝保留集合中的旧权限行。
    hits = await (await get_registry()).allowed(hits)

    if use_rerank:
        from src.agents.knowledge.reranker import rerank_docs
        hits = await rerank_docs(query, hits, top_k=top_k)

    # 子块用于召回和排序，返回各自索引行中的授权父块作为可引用上下文。
    parents = {}
    for index, hit in enumerate(hits):
        key = hit.get("parent_id", index)
        parents.setdefault(key, {**hit, "text": hit.get("parent_text") or hit["text"]})
    return list(parents.values())[:rerank_top_k]


def format_doc_context(hits: list[dict]) -> str:
    """将检索结果格式化为 LLM 可读的上下文字符串。
       统一格式: 片段1 [文档名, 第X页]: 内容... 。
    """
    if not hits:
        return ""
    parts = []
    for i, hit in enumerate(hits, 1):
        source = f"[{hit['doc_name']}, 第{hit.get('page_number', '?')}页]"
        parts.append(f"片段{i} {source}:\n{hit['text']}")
    return "\n\n---\n\n".join(parts)


async def search_docs(
    question: str,
    embedding_model: Embeddings,
    milvus_client: MilvusClient,
    llm: BaseChatModel,
    top_k: int = 20,
    rerank_top_k: int = 5,
    doc_type: str | None = None,
    role: str = "patient",
    use_hyde: bool = True,
    *,
    access: UserContext | None = None,
) -> str:
    """文档 RAG 检索 + Reranker 精排 + HyDE 增强 + 生成回答。"""
    try:
        hits = await search_docs_raw(
            question, embedding_model, milvus_client,
            top_k=top_k, rerank_top_k=rerank_top_k, doc_type=doc_type,
            llm=llm, use_hyde=use_hyde, access=access, rewrite=True,
        )
        evidence = doc_evidence(hits)
    except Exception:
        return evidence_message("verification_failed")
    return await answer_from_evidence(question, evidence, llm, role)
