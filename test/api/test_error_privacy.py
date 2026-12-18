from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src import main
from src.api.routers import knowledge
from src.core.auth import Principal

SECRET_ERROR = "SELECT patient_phone FROM secret_table at D:/private/internal.py"


def fail(*args, **kwargs):
    raise ConnectionRefusedError(SECRET_ERROR)


async def async_fail(*args, **kwargs):
    fail()


@pytest.mark.parametrize("endpoint", ["list", "delete"])
@pytest.mark.parametrize("dependency_failure", [False, True])
def test_knowledge_errors_never_return_internal_exception(monkeypatch, endpoint, dependency_failure):
    app = FastAPI()
    app.include_router(knowledge.router)
    app.dependency_overrides[knowledge.get_current_user] = lambda: Principal("1", "operation")
    client = SimpleNamespace(delete=fail, query=fail, close=lambda: None)
    monkeypatch.setattr(knowledge, "_get_deps", fail if dependency_failure else lambda: (None, client))
    monkeypatch.setattr(knowledge, "ensure_knowledge_collection", lambda *args: None)
    http = TestClient(app, raise_server_exceptions=False)
    response = http.get("/api/v1/knowledge/docs") if endpoint == "list" else http.delete("/api/v1/knowledge/docs/demo")
    assert response.status_code == 500
    assert response.json() == {"detail": "服务暂时不可用，请稍后再试"}
    assert SECRET_ERROR not in response.text


@pytest.mark.parametrize("dependency", ["postgres", "redis", "minio", "milvus", "neo4j"])
def test_dependency_health_exposes_exception_type_only(monkeypatch, dependency):
    async def ok(*args):
        return None

    class Connection:
        async def __aenter__(self):
            if dependency == "postgres":
                fail()
            return SimpleNamespace(execute=ok)

        async def __aexit__(self, *args):
            return False

    async def redis():
        return SimpleNamespace(ping=async_fail if dependency == "redis" else ok)

    monkeypatch.setattr(main, "engine", SimpleNamespace(connect=Connection))
    monkeypatch.setattr(main, "get_redis_client", redis)
    monkeypatch.setattr(main, "get_minio_client", lambda: SimpleNamespace(bucket_exists=fail if dependency == "minio" else lambda *args: True))
    monkeypatch.setattr(main, "check_milvus_health", fail if dependency == "milvus" else lambda: None)
    monkeypatch.setattr(main, "get_milvus_dependency", lambda: "test-alias")
    monkeypatch.setattr(main, "get_neo4j_driver", lambda: SimpleNamespace(verify_connectivity=async_fail if dependency == "neo4j" else ok))
    app = FastAPI()
    app.add_api_route("/health/deps", main.health_deps)
    app.dependency_overrides[main.get_milvus_dependency] = lambda: "test-alias"
    response = TestClient(app).get("/health/deps")
    assert response.status_code == 200
    assert response.json()["dependencies"][dependency] == {"ok": False, "error": "ConnectionRefusedError"}
    assert SECRET_ERROR not in response.text


def test_dependency_health_catches_initial_milvus_connection_failure(monkeypatch):
    async def ok(*args):
        return None

    async def redis_client():
        return SimpleNamespace(ping=ok)

    class Connection:
        async def __aenter__(self):
            return SimpleNamespace(execute=ok)

        async def __aexit__(self, *args):
            return False

    monkeypatch.setattr(main, "engine", SimpleNamespace(connect=Connection))
    monkeypatch.setattr(main, "get_redis_client", redis_client)
    monkeypatch.setattr(main, "get_minio_client", lambda: SimpleNamespace(bucket_exists=lambda *args: True))
    monkeypatch.setattr(main, "get_neo4j_driver", lambda: SimpleNamespace(verify_connectivity=ok))
    def connection_failure():
        raise ConnectionRefusedError(SECRET_ERROR)

    app = FastAPI()
    app.add_api_route("/health/deps", main.health_deps)
    app.dependency_overrides[main.get_milvus_dependency] = connection_failure
    monkeypatch.setattr(main, "get_milvus_dependency", connection_failure)
    response = TestClient(app, raise_server_exceptions=False).get("/health/deps")
    assert response.status_code == 200
    assert response.json()["status"] == "degraded"
    assert response.json()["dependencies"]["milvus"]["error"] == "ConnectionRefusedError"
    assert SECRET_ERROR not in response.text
