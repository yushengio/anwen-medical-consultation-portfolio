from __future__ import annotations

from enum import Enum
from typing import Annotated, Any

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field


class InquiryPhase(str, Enum):
    NEW = "NEW"
    CLARIFY = "CLARIFY"
    SYMPTOM_CONFIRM = "SYMPTOM_CONFIRM"
    AWAIT_BOOKING = "AWAIT_BOOKING"
    END = "END"


class CandidateDisease(BaseModel):
    name: str
    confidence: float = 0.0
    base_confidence: float = 0.0
    matched_symptoms: list[str] = Field(default_factory=list)
    all_symptoms: list[str] = Field(default_factory=list)
    department: str = ""
    checks: list[str] = Field(default_factory=list)
    complications: list[str] = Field(default_factory=list)
    easy_get: str = ""


class PatientContext(BaseModel):
    patient_id: int | None = None
    age: int | None = None
    gender: str | None = None
    allergy_history: list[str] = Field(default_factory=list)
    medical_history: list[str] = Field(default_factory=list)
    long_term_memories: list[str] = Field(default_factory=list)


class InquiryResult(BaseModel):
    patient_id: int | None = None
    patient_context: dict[str, Any] = Field(default_factory=dict)
    confirmed_symptoms: list[str] = Field(default_factory=list)
    denied_symptoms: list[str] = Field(default_factory=list)
    unmatched_symptoms: list[str] = Field(default_factory=list)
    primary_disease: str = ""
    primary_confidence: float = 0.0
    suspected_diseases: list[str] = Field(default_factory=list)
    department: str = ""
    recommended_checks: list[str] = Field(default_factory=list)
    total_rounds: int = 0
    session_id: str = ""
    urgency_level: str = "normal"
    force_conclude: bool = False
    low_discrimination: bool = False


class InquiryState(BaseModel):
    messages: Annotated[list[BaseMessage], add_messages] = Field(default_factory=list)
    user_id: str = "anonymous"
    session_id: str = ""
    phase: InquiryPhase = InquiryPhase.NEW
    round: int = 0
    clarify_streak: int = 0
    booking_reask: int = 0
    consultation_id: int | None = None
    low_discrimination: bool = False
    force_conclude: bool = False
    patient_context: PatientContext = Field(default_factory=PatientContext)
    confirmed_symptoms: list[str] = Field(default_factory=list)
    denied_symptoms: list[str] = Field(default_factory=list)
    unsure_symptoms: list[str] = Field(default_factory=list)
    unmatched_symptoms: list[str] = Field(default_factory=list)
    asked_symptoms: list[str] = Field(default_factory=list)
    pending_ask_symptoms: list[str] = Field(default_factory=list)
    candidate_diseases: list[CandidateDisease] = Field(default_factory=list)
    result: InquiryResult | None = None
    trace: dict[str, Any] = Field(default_factory=dict)
