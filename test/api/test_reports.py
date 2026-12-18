import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient


@pytest.mark.asyncio
async def test_reports_upload_owner_isolation_and_delete(fake_redis,fake_llm,monkeypatch):
    from src.api.routers import reports
    from src.core.auth import Principal
    app=FastAPI()
    app.include_router(reports.router)
    identity = {"user_id":"1"}
    app.dependency_overrides[reports.get_current_user] = lambda:Principal(identity["user_id"],"patient")
    app.dependency_overrides[reports.get_redis_client] = lambda:fake_redis
    monkeypatch.setattr(reports,"get_chat_model",lambda *_:fake_llm([{"items":[{
        "name":"合成项","raw_value":"8","unit":"mg/L","reference":"1-5","page":1,"quote":"合成项 8 mg/L 1-5"}]}]))
    async with AsyncClient(transport=ASGITransport(app=app),base_url="http://test") as client:
        response=await client.post("/api/v1/reports",files={"file":("test.txt","合成项 8 mg/L 1-5".encode())})
        assert response.status_code == 200
        report_id=response.json()["report_id"]
        assert response.json()["items"][0]["comparison"] == "high"
        assert (await client.get("/api/v1/reports")).json()["reports"][0]["report_id"] == report_id
        identity["user_id"]="2"
        assert (await client.get("/api/v1/reports/"+report_id)).status_code == 404
        assert (await client.delete("/api/v1/reports/"+report_id)).status_code == 404
        identity["user_id"]="1"
        assert (await client.delete("/api/v1/reports/"+report_id)).status_code == 200
        assert (await client.get("/api/v1/reports/"+report_id)).status_code == 404
        response=await client.post("/api/v1/reports",files={"file":("bad.pdf",b"invalid")})
        assert response.status_code == 422 and "Traceback" not in response.text


@pytest.mark.asyncio
async def test_report_emergency_does_not_initialize_model(fake_redis,monkeypatch):
    from src.api.routers import reports
    from src.core.auth import Principal
    app=FastAPI()
    app.include_router(reports.router)
    app.dependency_overrides[reports.get_current_user]=lambda:Principal("1","patient")
    app.dependency_overrides[reports.get_redis_client]=lambda:fake_redis
    monkeypatch.setattr(reports,"get_chat_model",lambda *_:pytest.fail("急症不应调用模型"))
    async with AsyncClient(transport=ASGITransport(app=app),base_url="http://test") as client:
        response=await client.post("/api/v1/reports",files={"file":("urgent.txt",b"test")},data={"symptoms":"呼吸困难"})
        assert response.status_code == 200 and "120" in response.json()["message"]
