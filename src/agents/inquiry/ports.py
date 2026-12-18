"""问诊流程依赖的边界接口。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from src.agents.inquiry.state import CandidateDisease, InquiryResult, PatientContext


@dataclass
class ConsultationCreate:
    patient_id: int | None
    session_id: str
    chief_complaint: str
    diagnosis: str | None
    department: str | None
    urgency_level: str = "normal"
    status: str = "pending_booking"
    inquiry_result: dict[str, Any] | None = None


@dataclass(frozen=True)
class Appointment:
    appointment_id: str
    department: str
    doctor_name: str
    date: str
    time_slot: str
    fee: float
    queue_number: int


class GraphRepo(Protocol):
    async def match_symptoms(self, names: list[str]) -> tuple[list[str], list[str]]: ...
    async def query_candidates(self, confirmed: list[str], top_k: int = 5) -> list[CandidateDisease]: ...


class SymptomVectorIndex(Protocol):
    async def nearest(self, names: list[str], threshold: float) -> tuple[dict[str, str], list[str]]: ...


class ConsultationRepo(Protocol):
    async def load_patient_context(self, patient_id: int | None) -> PatientContext: ...
    async def create(self, record: ConsultationCreate) -> int | None: ...
    async def update_status(
        self,
        consultation_id: int,
        status: str,
        appointment_info: dict[str, Any] | None = None,
        urgency_level: str | None = None,
    ) -> None: ...


class AppointmentService(Protocol):
    async def book(self, result: InquiryResult) -> Appointment: ...
