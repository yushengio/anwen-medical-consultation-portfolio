# src/agents/knowledge/reranker.py

from __future__ import annotations

import asyncio

from loguru import logger

from src.core.config import get_settings

settings = get_settings()


async def rerank_docs(
    query: str,
    documents: list[dict],
    top_k: int = 3,
) -> list[dict]:
    """
    使用 DashScope Reranker 对检索结果精排。
    输入：query + 粗检索结果列表（每个元素含 "text" 字段）
    输出：按相关性重排后的 top_k 结果
    """
    if not documents:
        return []

    if top_k == 0 or len(documents) < 2:
        return documents[:top_k]
    if not settings.DASHSCOPE_API_KEY:
        return fallback(documents, top_k, "not_configured")

    try:
        from dashscope import TextReRank

        texts = [doc.get("text", "") for doc in documents]
        response = await asyncio.to_thread(
            TextReRank.call,
            api_key=settings.DASHSCOPE_API_KEY,
            model=settings.RERANK_MODEL,
            timeout=settings.LLM_TIMEOUT_SECONDS,
            query=query,
            documents=texts,
            top_n=top_k,
            return_documents=False,
        )

        if response.status_code != 200:
            logger.warning("精排调用失败 | status={} | code={}", response.status_code, response.code)
            return fallback(documents, top_k, str(response.code))

        reranked = []
        for item in response.output.results:
            idx = item.index
            doc = documents[idx].copy()
            doc["rerank_score"] = item.relevance_score
            doc["retrieval_status"] = {"reranker": "success", "model": settings.RERANK_MODEL}
            reranked.append(doc)

        return reranked

    except ImportError:
        logger.warning("dashscope 未安装，回退到向量距离排序")
        return fallback(documents, top_k, "sdk_unavailable")
    except Exception as e:
        logger.warning("精排失败，沿用检索排序 | type={}", type(e).__name__)
        return fallback(documents, top_k, type(e).__name__)

def fallback(documents: list[dict], top_k: int, code: str) -> list[dict]:
    return [
        {**doc, "retrieval_status": {"reranker": "failed", "code": code, "model": settings.RERANK_MODEL}}
        for doc in documents[:top_k]
    ]
