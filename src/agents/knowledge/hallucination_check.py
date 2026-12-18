"""校验回答及其引用，核验失败时关闭肯定回答。"""
from typing import Literal

from langchain_core.language_models import BaseChatModel
from loguru import logger
from pydantic import BaseModel, Field, StrictBool

from src.agents.knowledge.prompts import HALLUCINATION_CHECK_PROMPT

EvidenceStatus = Literal["grounded", "unsupported", "verification_failed", "insufficient_data"]


class GroundingAudit(BaseModel):
    is_grounded: StrictBool
    unsupported_claims: list[str]
    confidence: float = Field(ge=0, le=1, strict=True)


async def check_hallucination(
    question: str, evidence: str, answer: str, llm: BaseChatModel, threshold: float = 0.7,
) -> dict:
    if not evidence.strip():
        return {"status": "insufficient_data", "is_grounded": False, "unsupported_claims": [], "confidence": 0}
    prompt = HALLUCINATION_CHECK_PROMPT.format(question=question, evidence=evidence, answer=answer)
    try:
        result = GroundingAudit.model_validate(await llm.with_structured_output(GroundingAudit).ainvoke(prompt))
    except Exception as error:
        logger.warning("证据核验失败 | type={}", type(error).__name__)
        return {"status": "verification_failed", "is_grounded": False, "unsupported_claims": [], "confidence": 0}

    grounded = result.is_grounded and not result.unsupported_claims and result.confidence >= threshold
    return {**result.model_dump(), "is_grounded": grounded, "status": "grounded" if grounded else "unsupported"}
