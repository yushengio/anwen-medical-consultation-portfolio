from dataclasses import dataclass


@dataclass(frozen=True)
class UserContext:
    user_id: str
    session_id: str
    patient_id: int | None = None
    role: str = "patient"
    department_id: int | None = None
