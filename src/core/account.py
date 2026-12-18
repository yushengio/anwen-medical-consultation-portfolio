"""账号、角色与服务端患者和科室绑定。"""
from sqlalchemy import Boolean, CheckConstraint, ForeignKey, String, true
from sqlalchemy.orm import Mapped, mapped_column

from src.core.base_model import BaseModel


class Account(BaseModel):
    __tablename__ = "accounts"
    __table_args__ = (
        CheckConstraint("role IN ('patient', 'doctor', 'pharmacist', 'operation')", name="ck_accounts_role"),
        CheckConstraint("patient_id IS NULL OR role = 'patient'", name="ck_accounts_patient"),
        CheckConstraint("role = 'doctor' OR department_id IS NULL", name="ck_accounts_department"),
    )

    username: Mapped[str] = mapped_column(String(64), unique=True)
    password_hash: Mapped[str] = mapped_column(String(60))
    role: Mapped[str] = mapped_column(String(16))
    active: Mapped[bool] = mapped_column(Boolean, server_default=true())
    patient_id: Mapped[int | None] = mapped_column(ForeignKey("patients.id", ondelete="SET NULL"), unique=True)
    department_id: Mapped[int | None] = mapped_column(ForeignKey("departments.id", ondelete="SET NULL"))
