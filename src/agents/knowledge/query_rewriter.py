"""查询改写使用结构化结果，失败保留原问题。"""
from langchain_core.language_models import BaseChatModel
from loguru import logger
from pydantic import BaseModel, Field

from src.agents.knowledge.prompts import QUERY_REWRITE_PROMPT


class QueryRewrite(BaseModel):
    queries: list[str] = Field(min_length=1, max_length=5)
    intent: str = "knowledge_qa"


async def rewrite_query(question: str, llm: BaseChatModel, role: str = "patient") -> dict:
    try:
        result = await llm.with_structured_output(QueryRewrite).ainvoke(
            QUERY_REWRITE_PROMPT.format(question=question, role=role),
        )
        parsed = QueryRewrite.model_validate(result)
        if not all(query.strip() for query in parsed.queries):
            raise ValueError("改写查询为空")
        return parsed.model_dump()
    except Exception as error:
        logger.warning("查询改写失败 | type={}", type(error).__name__)
        return {"queries": [question], "intent": "knowledge_qa"}
