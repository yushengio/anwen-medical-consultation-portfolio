import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.api.routers import chat, knowledge


@pytest.mark.parametrize(("verb", "path"), [
    ("post", "/api/v1/chat"), ("post", "/api/v1/chat/stream"),
    ("get", "/api/v1/knowledge/docs"),
])
def test_business_routes_require_bearer(verb, path, monkeypatch):
    monkeypatch.setattr(knowledge, "_get_deps", lambda: pytest.fail("匿名访问不应进入存储"))
    app = FastAPI()
    app.include_router(chat.router)
    app.include_router(knowledge.router)
    http = TestClient(app, raise_server_exceptions=False)
    response = getattr(http, verb)(path, **({
        "json": {"session_id": "private", "message": "测试"}
    } if verb == "post" else {}))
    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"


@pytest.mark.asyncio
async def test_documents_authorized_in_storage_before_embedding_hits_are_returned():
    from src.agents.context import UserContext
    from src.agents.knowledge.doc_rag import search_docs_raw

    class Storage:
        def search(self, *, filter, **kwargs):
            if 'acl_role == "doctor"' in filter and "acl_department_id == 7" in filter:
                return [[]]
            raise AssertionError("科室权限没有到达存储过滤层")

    class Embeddings:
        async def aembed_query(self, text):
            return [0.1]

    assert await search_docs_raw(
        "测试", Embeddings(), Storage(),
        access=UserContext("1", "s", role="doctor", department_id=7), use_hybrid=False,
    ) == []


def test_login_validation_does_not_echo_password():
    from src.api.routers import auth
    from src.core.exceptions import register_exception_handlers

    app = FastAPI()
    register_exception_handlers(app)
    app.include_router(auth.router)
    sensitive_value = "synthetic-test-password"
    response = TestClient(app).post(
        "/api/v1/auth/login", json={"username": "test", "password": [sensitive_value]},
    )
    assert response.status_code == 422
    assert sensitive_value not in response.text


def test_signed_in_identity_uses_server_role_and_patient_binding(monkeypatch):
    from types import SimpleNamespace

    from src.api.routers import auth
    from src.core.config import Settings, get_settings
    from src.infra.database import get_db
    from src.utils.password_utils import hash_password

    password = "isolated-test-password"
    account = SimpleNamespace(
        id=12, active=True, role="patient", patient_id=4, department_id=None,
        password_hash=hash_password(password),
    )

    class Database:
        async def scalar(self, statement):
            return account if statement.compile().params["username_1"] == "demo" else None

        async def get(self, model, identity):
            return account if identity == account.id else None

    class Inquiry:
        async def is_active(self, context):
            assert context.user_id == "12" and context.patient_id == 4
            return False

    class Agent:
        async def ainvoke(self, _, *, config, context):
            assert config["configurable"]["thread_id"].startswith("12:")
            assert context.user_id == "12" and context.patient_id == 4 and context.role == "patient"
            return {"messages": [SimpleNamespace(content="预期回复")]}

    async def agent_factory():
        return Agent()

    app = FastAPI()
    app.include_router(auth.router)
    app.include_router(chat.router)
    app.include_router(knowledge.router)
    app.dependency_overrides[get_db] = Database
    app.dependency_overrides[get_settings] = lambda: Settings(AUTH_JWT_SECRET="fake-test-secret-for-auth-tests-1234")
    async def allow(_):
        return None
    app.dependency_overrides[chat.get_rate_check] = lambda: allow
    app.dependency_overrides[chat.get_inquiry_service] = Inquiry
    app.dependency_overrides[chat.get_supervisor_agent_factory] = lambda: agent_factory
    monkeypatch.setattr(knowledge, "_get_deps", lambda: pytest.fail("无权限操作不能访问存储"))
    client = TestClient(app)

    login = client.post("/api/v1/auth/login", json={"username": "demo", "password": password})
    assert login.status_code == 200
    assert login.headers["cache-control"] == "no-store"
    token = login.json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}
    payload = {"session_id": "test", "message": "你好"}
    assert client.post("/api/v1/chat", json=payload, headers=headers).json()["reply"] == "预期回复"
    assert client.post("/api/v1/chat", json={**payload, "user_id": "13"}, headers=headers).status_code == 403
    assert client.post("/api/v1/chat", json={**payload, "patient_id": 5}, headers=headers).status_code == 403
    assert client.post("/api/v1/chat", json={**payload, "role": "doctor"}, headers=headers).status_code == 422
    assert client.delete("/api/v1/knowledge/docs/demo", headers=headers).status_code == 403
    content, sig = token.rsplit(".", 1)
    invalid_token = content + "." + ("A" if sig[0] != "A" else "B") + sig[1:]
    assert client.post("/api/v1/chat", json=payload, headers={"Authorization": f"Bearer {invalid_token}"}).status_code == 401
    account.active = False
    assert client.post("/api/v1/chat", json=payload, headers=headers).status_code == 401
