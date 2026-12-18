import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.agents.inquiry.service import InquiryTurnResult
from src.agents.inquiry.state import InquiryPhase, InquiryState
from src.api.routers import auth, chat, knowledge, operations
from src.core import demo_trace
from src.core.auth import Principal
from src.core.config import Settings
from src.infra.database import get_db


def test_chat_trace_is_role_gated_and_redacted(monkeypatch):
    monkeypatch.setattr(demo_trace, "get_settings", lambda: Settings(DEMO_TRACE_ENABLED=True))
    turn = InquiryTurnResult(
        "回复", InquiryPhase.CLARIFY, 1, False, InquiryState(),
        {"entry": "first_turn", "nodes": ["extract_symptoms"], "phone": "13812345678"},
    )

    doctor = chat._response_for_turn(turn, "s", debug=False, role="doctor")
    patient = chat._response_for_turn(turn, "s", debug=False, role="patient")

    assert doctor.trace["entry"] == "first_turn"
    assert "phone" not in doctor.trace and "13812345678" not in str(doctor.trace)
    assert patient.trace is None


@pytest.mark.asyncio
async def test_current_identity_reports_effective_trace_capability(monkeypatch):
    monkeypatch.setattr(demo_trace, "get_settings", lambda: Settings(DEMO_TRACE_ENABLED=True))

    doctor = await auth.current_identity(Principal("1", "doctor", department_id=7))
    patient = await auth.current_identity(Principal("2", "patient", patient_id=3))

    assert doctor["demo_trace_enabled"] is True
    assert patient["demo_trace_enabled"] is False


def test_chat_demo_inquiry_entry_is_rejected_when_trace_is_disabled(monkeypatch):
    monkeypatch.setattr(demo_trace, "get_settings", lambda: Settings(DEMO_TRACE_ENABLED=False))
    app = FastAPI()
    app.include_router(chat.router)
    app.dependency_overrides[chat.get_current_user] = lambda: Principal("1", "doctor")
    app.dependency_overrides[chat.get_inquiry_service] = lambda: object()

    async def allow(_user_id):
        return None

    app.dependency_overrides[chat.get_rate_check] = lambda: allow
    response = TestClient(app).post(
        "/api/v1/chat", json={"session_id": "s", "message": "我不舒服", "demo_inquiry": True},
    )

    assert response.status_code == 403
    assert response.json() == {"detail": "问诊过程 trace 仅对已启用的医生/运营账号开放"}


def test_chat_demo_inquiry_returns_redacted_trace_to_doctor(monkeypatch):
    monkeypatch.setattr(demo_trace, "get_settings", lambda: Settings(DEMO_TRACE_ENABLED=True))
    monkeypatch.setattr(chat, "get_settings", lambda: Settings(DEMO_TRACE_ENABLED=True))

    class DemoInquiryService:
        def __init__(self):
            self.starts = []

        async def is_active(self, _context):
            return False

        async def handle_turn(self, _context, _message, *, start=False):
            self.starts.append(start)
            state = InquiryState(phase=InquiryPhase.CLARIFY, round=1)
            return InquiryTurnResult(
                "请继续描述", state.phase, state.round, False, state,
                {"entry": "first_turn", "phone": "13812345678", "id_card": "11010519491231002X",
                 "api_key": "sk-demo-key-12345678"},
            )

    service = DemoInquiryService()
    app = FastAPI()
    app.include_router(chat.router)
    app.dependency_overrides[chat.get_current_user] = lambda: Principal("1", "doctor", department_id=7)
    app.dependency_overrides[chat.get_inquiry_service] = lambda: service

    async def allow(_user_id):
        return None

    app.dependency_overrides[chat.get_rate_check] = lambda: allow
    response = TestClient(app).post(
        "/api/v1/chat", json={"session_id": "s", "message": "我不舒服", "demo_inquiry": True},
    )

    assert response.status_code == 200
    assert response.json()["trace"]["entry"] == "first_turn"
    assert "13812345678" not in response.text
    assert "11010519491231002X" not in response.text
    assert "sk-demo-key-12345678" not in response.text
    assert service.starts == [True]


@pytest.mark.asyncio
async def test_knowledge_search_trace_is_optional_and_role_gated(monkeypatch):
    monkeypatch.setattr(demo_trace, "get_settings", lambda: Settings(DEMO_TRACE_ENABLED=True))
    received = []

    async def search(*_args, trace=None, **_kwargs):
        received.append(trace)
        if trace is not None:
            trace.update({"channels": {"doc_rag": "成功"}, "phone": "13812345678"})
        return "受控答案"

    monkeypatch.setattr(knowledge, "multi_channel_search", search)
    monkeypatch.setattr(knowledge, "get_chat_model", lambda *_: object())
    request = knowledge.KnowledgeSearch(question="合成问题", channels=["nl2sql"])

    doctor = await knowledge.search(request, Principal("1", "doctor", department_id=7), object())
    patient = await knowledge.search(request, Principal("2", "patient", patient_id=3), object())

    assert doctor["trace"]["channels"]["doc_rag"] == "成功"
    assert "13812345678" not in str(doctor["trace"])
    assert "trace" not in patient
    assert received[0] is not None and received[1] is None


@pytest.mark.asyncio
async def test_operations_trace_is_optional_and_redacted(monkeypatch):
    monkeypatch.setattr(demo_trace, "get_settings", lambda: Settings(DEMO_TRACE_ENABLED=True))

    async def run_query(*_args, **_kwargs):
        return {"status": "success", "trace": {"sql": "SELECT 1", "id_card": "11010519491231002X"}}

    monkeypatch.setattr(operations, "run_query", run_query)
    monkeypatch.setattr(operations, "get_chat_model", lambda *_: object())
    request = chat.ChatRequest(session_id="s", message="合成统计")

    result = await operations.query(request, Principal("1", "operation"), object(), object())

    assert result["trace"]["sql"] == "SELECT 1"
    assert "11010519491231002X" not in str(result["trace"])


def test_knowledge_trace_requires_flag_and_internal_role(monkeypatch):
    monkeypatch.setattr(demo_trace, "get_settings", lambda: Settings(DEMO_TRACE_ENABLED=True))
    async def search(*_args, trace=None, **_kwargs):
        if trace is not None:
            trace.update({"channels": {"doc_rag": "成功"}, "phone": "13812345678"})
        return "受控答案"

    monkeypatch.setattr(knowledge, "multi_channel_search", search)
    monkeypatch.setattr(knowledge, "get_chat_model", lambda *_: object())
    app = FastAPI()
    app.include_router(knowledge.router)
    app.dependency_overrides[get_db] = lambda: object()
    app.dependency_overrides[knowledge.get_current_user] = lambda: Principal("1", "doctor", department_id=7)
    response = TestClient(app).post(
        "/api/v1/knowledge/search", json={"question": "合成问题", "channels": ["nl2sql"]},
    )
    assert response.status_code == 200
    assert response.json()["trace"]["channels"]["doc_rag"] == "成功"
    assert "phone" not in response.json()["trace"]
    assert "13812345678" not in response.text

    app.dependency_overrides[knowledge.get_current_user] = lambda: Principal("2", "patient", patient_id=3)
    patient_response = TestClient(app).post(
        "/api/v1/knowledge/search", json={"question": "合成问题", "channels": ["nl2sql"]},
    )
    assert "trace" not in patient_response.json()


def test_operations_trace_is_gated_and_redacted(monkeypatch):
    monkeypatch.setattr(demo_trace, "get_settings", lambda: Settings(DEMO_TRACE_ENABLED=True))

    async def query(*_args, **_kwargs):
        return {"status": "success", "trace": {"sql": "SELECT 1", "token": "secret", "table": {"rows": []}}}

    monkeypatch.setattr(operations, "run_query", query)
    monkeypatch.setattr(operations, "get_chat_model", lambda *_: object())
    app = FastAPI()
    app.include_router(operations.router)
    app.dependency_overrides[operations.authorized] = lambda: Principal("1", "operation")
    app.dependency_overrides[get_db] = lambda: object()
    app.dependency_overrides[operations.get_redis_client] = lambda: object()

    response = TestClient(app).post(
        "/api/v1/operations/query", json={"session_id": "s", "message": "合成统计"},
    )

    assert response.status_code == 200
    assert response.json()["trace"]["sql"] == "SELECT 1"
    assert "token" not in response.json()["trace"]
