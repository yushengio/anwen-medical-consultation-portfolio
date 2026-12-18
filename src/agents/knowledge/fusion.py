"""并行查询授权通道，保留每一路的执行状态和来源。"""
import asyncio
from typing import Literal

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from loguru import logger
from neo4j import AsyncDriver
from pymilvus import MilvusClient
from sqlalchemy.ext.asyncio import AsyncSession

from src.agents.context import UserContext
from src.agents.knowledge.doc_rag import search_docs_raw
from src.agents.knowledge.evidence import answer_from_evidence, doc_evidence, evidence_message, graph_evidence
from src.agents.knowledge.graph_rag import search_graph_raw, search_graph_raw_with_trace
from src.agents.knowledge.nl2sql import SQLAccess, format_sql_result

Channel = Literal["doc_rag", "graph_rag", "nl2sql"]
CHANNEL_LABELS = {"doc_rag": "文档", "graph_rag": "图谱", "nl2sql": "统计"}
DEFAULT_CHANNELS = ("doc_rag", "graph_rag")


async def multi_channel_search(
    question: str, llm: BaseChatModel, embedding_model: Embeddings, milvus_client: MilvusClient,
    neo4j_driver: AsyncDriver, db_session: AsyncSession | None = None, channels: list[Channel] | None = None,
    role: str = "patient", *, access: UserContext | None = None, doc_type: str | None = None,
    use_hyde: bool = True, trace: dict | None = None,
) -> str:
    from src.agents.knowledge.nl2sql import search_sql_raw

    selected = list(dict.fromkeys(DEFAULT_CHANNELS if channels is None else channels))
    if not selected or any(channel not in CHANNEL_LABELS for channel in selected):
        return "请选择有效的检索通道。"

    tasks = {}
    statuses = {}
    if trace is not None:
        trace.update({"entry": "knowledge_search", "channels": {}, "document_chunks": [], "graph_paths": []})
    sql_access = SQLAccess(access.user_id, access.role, access.department_id) if access else None
    for channel in selected:
        if channel == "nl2sql":
            if sql_access is None or not sql_access.permitted:
                statuses[channel] = "无权"
            elif db_session is None:
                statuses[channel] = "失败"
            else:
                tasks[channel] = search_sql_raw(question, llm, db_session, access=sql_access)
        elif access is None or not access.user_id or access.role not in {"patient", "doctor", "pharmacist"}:
            statuses[channel] = "无权"
        elif channel == "doc_rag":
            tasks[channel] = search_docs_raw(
                question, embedding_model, milvus_client, access=access, llm=llm,
                doc_type=doc_type, use_hyde=use_hyde, rewrite=True,
            )
        else:
            tasks[channel] = (
                search_graph_raw_with_trace(question, neo4j_driver, llm)
                if trace is not None else search_graph_raw(question, neo4j_driver, llm)
            )

    evidence = []
    sql_rows = []
    results = await asyncio.gather(*tasks.values(), return_exceptions=True)
    for channel, result in zip(tasks, results, strict=True):
        if isinstance(result, asyncio.CancelledError):
            raise result
        try:
            if isinstance(result, Exception):
                raise result
            if channel == "nl2sql":
                rows, sql = result
                if isinstance(rows, str):
                    statuses[channel] = "失败"
                    if trace is not None:
                        trace["blocked_sql_example"] = {
                            "sql": "DELETE FROM consultations",
                            "blocked": True,
                            "reason": "只读 SELECT 白名单策略",
                        }
                    continue
                sql_rows = rows
                statuses[channel] = "成功" if rows else "无结果"
                if trace is not None:
                    trace["sql"] = sql
            else:
                cypher = ""
                if channel == "graph_rag" and trace is not None:
                    result, cypher = result
                    trace["cypher"] = cypher
                    trace["graph_paths"] = result[:20]
                items = doc_evidence(result) if channel == "doc_rag" else graph_evidence(result)
                evidence.extend(items)
                statuses[channel] = "成功" if items else "无结果"
                if channel == "doc_rag" and trace is not None:
                    trace["document_chunks"] = [
                        {"doc_name": hit.get("doc_name"), "page": hit.get("page_number"),
                         "text": str(hit.get("text", ""))[:1000], "score": hit.get("score")}
                        for hit in result[:5]
                    ]
        except Exception as error:
            logger.warning("知识通道失败 | channel={} | type={}", channel, type(error).__name__)
            statuses[channel] = "失败"

    parts = []
    if evidence:
        parts.append(await answer_from_evidence(
            question, evidence, llm, access.role if access else role, trace=trace,
        ))
    if sql_rows:
        parts.append(format_sql_result(sql_rows))
    if not parts:
        failed = any(status in {"失败", "无权"} for status in statuses.values())
        parts.append(evidence_message("verification_failed" if failed else "insufficient_data"))
    parts.append(" / ".join(f"{CHANNEL_LABELS[channel]}：{statuses[channel]}" for channel in selected))
    if trace is not None:
        trace["channels"] = statuses
    return "\n\n".join(parts)
