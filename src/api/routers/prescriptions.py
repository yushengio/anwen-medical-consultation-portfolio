from __future__ import annotations

import hashlib
import re
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException
from loguru import logger
from pydantic import UUID4, BaseModel, ConfigDict, Field
from sqlalchemy.ext.asyncio import AsyncSession

from src.agents.knowledge.model import PrescriptionSubmission
from src.agents.knowledge.prescription_review import PostgresCatalog, ReviewResult, review_prescription_result
from src.core.auth import Principal
from src.core.config import get_settings
from src.core.deps import get_current_user
from src.core.llm import get_chat_model
from src.infra.database import get_db
from src.infra.redis_cache import get_redis_client

router = APIRouter(prefix="/api/v1/prescriptions", tags=["prescriptions"])
GENERAL_ERROR = "处方服务暂时不可用，请稍后重试"
REVIEW_EXPIRED = "审核结果不存在、已过期或已使用，请重新审核"
_PHONE = re.compile(r"(?<!\d)1[3-9]\d(?:[- ]?\d){8}(?!\d)")
_ID_CARD = re.compile(r"(?<!\d)(?:\d{15}|\d{17}[\dXx])(?!\d)")


class PrescriptionReviewRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1, max_length=8000)


class PrescriptionSubmitRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    review_id: UUID4
    acknowledged_risks: list[str] = Field(default_factory=list, max_length=100)


class PrescriptionRisk(BaseModel):
    id: str
    check: str
    reason: str


class PrescriptionReviewResponse(BaseModel):
    review_id: str
    result: ReviewResult
    risks: list[PrescriptionRisk]


class ReviewSnapshot(BaseModel):
    doctor_id: str
    result: ReviewResult
    risks: list[PrescriptionRisk]


class PrescriptionReviewService:
    async def review(self, question: str) -> ReviewResult:
        return await review_prescription_result(question, get_chat_model("fast"), PostgresCatalog())


def get_prescription_service() -> PrescriptionReviewService:
    return PrescriptionReviewService()


def _redact_identifiers(value):
    """递归清理完整审核结果的自由文本，保留结构和业务数值。"""
    if isinstance(value, str):
        return _ID_CARD.sub("[已脱敏]", _PHONE.sub("[已脱敏]", value))
    if isinstance(value, dict):
        return {key: _redact_identifiers(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_redact_identifiers(item) for item in value]
    return value


def _risk_items(result: ReviewResult) -> list[PrescriptionRisk]:
    items = {}

    def add(check: str, reason: str):
        reason = _redact_identifiers(reason)
        digest = hashlib.sha256(f"{check}\0{reason}".encode("utf-8")).hexdigest()[:12]
        risk = PrescriptionRisk(id=f"{check}:{digest}", check=check, reason=reason)
        if risk.id in items and items[risk.id] != risk:
            raise ValueError("风险标识冲突")
        items[risk.id] = risk

    for check in result.checks:
        if check.status == "passed":
            continue
        evidence = [entry for entry in check.evidence if entry.risk]
        if evidence:
            for entry in evidence:
                add(check.check, entry.detail)
        else:
            add(check.check, check.message)
        if check.check == "dosage" and check.risk_score is not None and check.risk_score >= 0.5:
            add(check.check, f"补充风险评分 {check.risk_score:.2f}：{check.risk_reason}")
    return list(items.values())


def _check_drug_identifiers(result: ReviewResult) -> None:
    if any(
        value and (_PHONE.search(value) or _ID_CARD.search(value))
        for drug in result.drugs
        for value in (drug.name, drug.dosage, drug.frequency, drug.route)
    ):
        raise HTTPException(409, "药品信息格式无效，请重新核对处方")


def _require_doctor(user: Principal) -> None:
    if user.role != "doctor":
        raise HTTPException(403, "只有医生账号可以审核和提交处方")


async def _review(service: PrescriptionReviewService, question: str) -> ReviewResult:
    try:
        return await service.review(question)
    except Exception as error:
        logger.warning("处方审核失败 | type={}", type(error).__name__)
        raise HTTPException(503, GENERAL_ERROR) from None


@router.post("/review", response_model=PrescriptionReviewResponse)
async def review_prescription(
    request: PrescriptionReviewRequest,
    user: Principal = Depends(get_current_user),
    service: PrescriptionReviewService = Depends(get_prescription_service),
    redis=Depends(get_redis_client),
):
    _require_doctor(user)
    result = await _review(service, request.question)
    _check_drug_identifiers(result)
    result = ReviewResult.model_validate(_redact_identifiers(result.model_dump(mode="json")))
    risks = _risk_items(result)
    review_id = str(uuid4())
    snapshot = ReviewSnapshot(doctor_id=user.user_id, result=result, risks=risks)
    try:
        saved = await redis.set(
            f"prescription:review:{review_id}", snapshot.model_dump_json(),
            ex=get_settings().PRESCRIPTION_REVIEW_TTL_SECONDS, nx=True,
        )
        if not saved:
            raise RuntimeError("审核快照未保存")
    except Exception as error:
        logger.warning("处方审核快照保存失败 | type={}", type(error).__name__)
        raise HTTPException(503, GENERAL_ERROR) from None
    return PrescriptionReviewResponse(review_id=review_id, result=result, risks=risks)


@router.post("/submit")
async def submit_prescription(
    request: PrescriptionSubmitRequest,
    user: Principal = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
    redis=Depends(get_redis_client),
):
    _require_doctor(user)
    review_id = str(request.review_id)
    key = f"prescription:review:{review_id}"
    try:
        raw = await redis.get(key)
        snapshot = ReviewSnapshot.model_validate_json(raw) if raw is not None else None
    except Exception as error:
        logger.warning("处方审核快照读取失败 | type={}", type(error).__name__)
        raise HTTPException(503, GENERAL_ERROR) from None
    if snapshot is None:
        raise HTTPException(409, REVIEW_EXPIRED)
    if snapshot.doctor_id != user.user_id:
        raise HTTPException(403, "当前医生无权提交该审核结果")
    result, risks = snapshot.result, snapshot.risks
    if result.blocking_reasons:
        raise HTTPException(409, "发现配伍禁忌，请删除对应药品后重新审核")
    if result.status == "execution_failed":
        raise HTTPException(409, "审核未能完成，请重新审核后提交处方")
    _check_drug_identifiers(result)
    required = {risk.id for risk in risks}
    acknowledged = request.acknowledged_risks
    if len(acknowledged) != len(set(acknowledged)) or set(acknowledged) != required:
        raise HTTPException(409, "请确认审核结果中的全部风险后再提交")

    # 先验证归属与确认，失败请求不消费；GETDEL 原子取出使并发提交只有一个能写库。
    # 一旦消费，不因写库失败恢复快照，避免提交状态不明时重复写入，需重新审核。
    try:
        consumed = await redis.getdel(key)
    except Exception as error:
        logger.warning("处方审核快照消费失败 | type={}", type(error).__name__)
        raise HTTPException(503, GENERAL_ERROR) from None
    if consumed != raw:
        raise HTTPException(409, REVIEW_EXPIRED)

    record = PrescriptionSubmission(
        doctor_id=user.user_id, review_id=review_id,
        drugs=[drug.model_dump(mode="json") for drug in result.drugs],
        risks=[{**risk.model_dump(), "acknowledged": True} for risk in risks],
    )
    try:
        db.add(record)
        await db.flush()
        submission_id = record.id
        await db.commit()
    except Exception as error:
        await db.rollback()
        logger.warning("处方提交记录保存失败 | type={}", type(error).__name__)
        raise HTTPException(503, "处方提交未能确认，请重新审核后重试") from None
    return {"submission_id": submission_id, "status": "submitted"}
