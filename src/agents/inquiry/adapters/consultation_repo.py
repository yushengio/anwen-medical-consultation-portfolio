from __future__ import annotations

from typing import Any

from loguru import logger
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from src.agents.inquiry.ports import ConsultationCreate
from src.agents.inquiry.state import PatientContext
from src.infra.database import AsyncSessionLocal
from src.modules.medical.model import Consultation, Department, Patient


class PostgresConsultationRepo:
    """问诊记录的 PostgreSQL 适配器；每个操作独立管理 AsyncSession。"""

    async def load_patient_context(self, patient_id: int | None) -> PatientContext:
        return await load_patient_context(patient_id)

    async def create(self, record: ConsultationCreate) -> int | None:
        try:
            async with AsyncSessionLocal() as session:
                department_id = None
                if record.department:
                    result = await session.execute(
                        select(Department.id).where(Department.name == record.department)
                    )
                    department_id = result.scalar_one_or_none()
                consultation = Consultation(
                    patient_id=record.patient_id,
                    session_id=record.session_id,
                    chief_complaint=record.chief_complaint,
                    diagnosis=record.diagnosis,
                    department_id=department_id,
                    urgency_level=record.urgency_level,
                    status=record.status,
                    inquiry_result=record.inquiry_result,
                )
                session.add(consultation)
                await session.flush()
                consultation_id = consultation.id
                await session.commit()
                return consultation_id
        except Exception as exc:
            logger.exception("问诊记录创建失败：{}", exc)
            return None

    async def update_status(
        self,
        consultation_id: int,
        status: str,
        appointment_info: dict[str, Any] | None = None,
        inquiry_result: dict[str, Any] | None = None,
        urgency_level: str | None = None,
    ) -> None:
        try:
            async with AsyncSessionLocal() as session:
                consultation = await session.get(Consultation, consultation_id)
                if consultation is None:
                    logger.warning("问诊记录 {} 不存在，无法更新状态", consultation_id)
                    return
                consultation.status = status
                if urgency_level is not None:
                    consultation.urgency_level = urgency_level
                if appointment_info is not None:
                    consultation.appointment_info = appointment_info
                if inquiry_result is not None:
                    consultation.inquiry_result = inquiry_result
                await session.commit()
        except Exception as exc:
            logger.exception("问诊记录状态更新失败：{}", exc)


async def load_patient_context(
    patient_id: int | None,
    db: AsyncSession | None = None,
    recent_consultations_limit: int = 5,
) -> PatientContext:
    """
    从 PostgreSQL 加载患者上下文：基本信息 + 近期问诊记录。
    patient_id 为 None 时返回空上下文。
    db 为 None 时自动创建 session。
    """
    if patient_id is None:
        return PatientContext()

    from src.infra.database import AsyncSessionLocal
    _own_session = db is None
    if _own_session:
        db = AsyncSessionLocal()

    try:
        # 查患者基本信息
        patient_result = await db.execute(
            select(Patient).where(Patient.id == patient_id)
        )
        patient = patient_result.scalar_one_or_none()
        if not patient:
            logger.warning(f"患者 ID {patient_id} 不存在")
            return PatientContext()

        # 解析既往病史和过敏史（数据库中用逗号分隔存储）
        medical_history = (
            [h.strip() for h in patient.medical_history.split(",") if h.strip()]
            if patient.medical_history else []
        )
        allergy_history = (
            [a.strip() for a in patient.allergy_history.split(",") if a.strip()]
            if patient.allergy_history else []
        )

        recent_result = await db.execute(
            select(Consultation.diagnosis)
            .where(Consultation.patient_id == patient_id, Consultation.diagnosis.is_not(None))
            .order_by(Consultation.created_at.desc())
            .limit(recent_consultations_limit)
        )
        recent_diagnoses = [diagnosis for diagnosis in recent_result.scalars().all() if diagnosis]

        return PatientContext(
            patient_id=patient_id,
            age=patient.age,
            gender=patient.gender,
            allergy_history=allergy_history,
            medical_history=[*medical_history, *recent_diagnoses],
        )
    except Exception as e:
        logger.error(f"加载患者上下文失败: {e}")
        return PatientContext()
    finally:
        if _own_session:
            await db.close()
