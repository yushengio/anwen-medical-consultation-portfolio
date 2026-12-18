"""真实模型与隔离中间件验收。运行时会创建并仅清理本测试自己的资源。"""
import asyncio
import itertools
import json
import os
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import asyncpg
import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from neo4j import AsyncGraphDatabase
from pymilvus import MilvusClient
from redis.asyncio import Redis
from sqlalchemy import text
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from src.agents.context import UserContext
from src.agents.knowledge import doc_rag, fusion, nl2sql
from src.agents.knowledge.doc_ingestion import index_pages
from src.agents.knowledge.document_registry import get_registry, registry_key
from src.agents.knowledge.sql_policy import SQLAccess
from src.agents.operations import run_query
from src.api.routers import auth, chat, operations
from src.core.account import Account
from src.core.config import get_settings
from src.core.llm import get_chat_model, get_embeddings
from src.infra.database import get_db
from src.infra.redis_cache import get_redis_client
from src.utils.password_utils import hash_password
from test.fakes import FakeChatModel


@pytest.mark.integration
@pytest.mark.asyncio
async def test_real_channels_chatbi_and_pool_recovery(monkeypatch):
    settings = get_settings()
    run_id = "integration_" + uuid4().hex
    report = {"run_id": run_id, "llm": settings.LLM_PROVIDER, "embedding": settings.embedding_model_id,
              "checks": {}, "cleanup": {}}
    output = Path("output/evaluations") / (run_id + ".json")
    output.parent.mkdir(parents=True, exist_ok=True)
    admin = await asyncpg.connect(host=settings.DB_HOST, port=settings.DB_PORT,
                                 user=settings.DB_USER, password=settings.DB_PASSWORD, database="postgres")
    await admin.execute(f'CREATE DATABASE "{run_id}"')
    engine = create_async_engine(settings.DATABASE_URL.rsplit("/", 1)[0] + "/" + run_id,
                                 hide_parameters=True, pool_size=2, max_overflow=0)
    db = SimpleNamespace(bind=engine)
    redis = Redis(host=settings.REDIS_HOST, port=settings.REDIS_PORT, password=settings.REDIS_PASSWORD or None,
                  db=settings.REDIS_DB)
    driver = AsyncGraphDatabase.driver(settings.NEO4J_URI, auth=(settings.NEO4J_USER, settings.NEO4J_PASSWORD))
    milvus = await asyncio.to_thread(MilvusClient, uri=f"http://{settings.MILVUS_HOST}:{settings.MILVUS_PORT}")
    context = UserContext(run_id, run_id, role="doctor", department_id=7)
    llm, embedding = get_chat_model("fast"), get_embeddings()
    plans = []
    original_validate = nl2sql._validate_sql

    def audit_plan(sql, *, access=None):
        valid, compiled = original_validate(sql, access=access)
        plans.append({"sql":sql,"valid":valid,"compiled":compiled})
        return valid, compiled

    monkeypatch.setattr(nl2sql,"_validate_sql",audit_plan)

    def record(name, value=True):
        report["checks"][name] = value
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    try:
        env = {**os.environ, "DB_NAME": run_id}
        for command in [("upgrade", "head"), ("check",)]:
            process = await asyncio.create_subprocess_exec(
                os.sys.executable, "-m", "alembic", *command, env=env,
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
            await process.communicate()
            assert process.returncode == 0, "隔离数据库迁移验收失败"
        record("alembic_upgrade_and_check")
        async with engine.begin() as connection:
            await connection.execute(text("INSERT INTO departments(id,name) VALUES (7,'测试科室甲'),(8,'测试科室乙')"))
            # 测试表替身仅替换隔离库的业务数据，不触及默认库。
            await connection.execute(text("CREATE TABLE ext03_counts(department_id int, created_at timestamp, status text, urgency_level text)"))
            await connection.execute(text("INSERT INTO ext03_counts VALUES (7,date_trunc('month',CURRENT_DATE)-interval '3 days','completed','normal'),(8,date_trunc('month',CURRENT_DATE)-interval '3 days','completed','normal')"))
            # 生产查询访问 consultations，采用迁移生成的真实表并补齐必需数据。
            await connection.execute(text("INSERT INTO patients(id,name,gender,age) VALUES(1,'合成验收患者','男',30)"))
            await connection.execute(text("INSERT INTO consultations(patient_id,department_id,created_at,status,urgency_level) SELECT 1,department_id,created_at,status,urgency_level FROM ext03_counts"))
        await index_pages([(1, "工程验收资料：测试科室甲提供工程演示服务，资料仅用于软件测试。")], embedding, milvus,
                          doc_name=run_id, doc_type="sop", category="测试", acl_role="doctor",
                          acl_department_id=7, collection_name=run_id)
        async with driver.session() as session:
            await session.run("CREATE (:Disease {name:$name, description:'仅用于软件工程验收的合成资料'})", name=run_id)

        # 仅指定隔离集合；实际嵌入、检索、模型及证据核验保持生产实现。
        async def isolated_docs(*args, **kwargs):
            return await doc_rag.search_docs_raw(*args, **kwargs, collection_name=run_id)
        monkeypatch.setattr(fusion, "search_docs_raw", isolated_docs)
        question = f"请查询合成验收资料、图谱中名为{run_id}的Disease的description；统计仅需查询consultations问诊总量COUNT(*)。不要查患者明细。"
        channels = ["doc_rag", "graph_rag", "nl2sql"]
        for count in range(1, 4):
            for selected in itertools.combinations(channels, count):
                answer = await fusion.multi_channel_search(question, llm, embedding, milvus, driver,
                    db_session=db, channels=list(selected), access=context, use_hyde=False)
                labels = {"doc_rag": "文档", "graph_rag": "图谱", "nl2sql": "统计"}
                record("channels_" + "+".join(selected), {"answer": answer, "all_succeeded": all(
                    labels[channel] + "：成功" in answer for channel in selected)})
        # 科室过滤必须在真实存储执行前生效。
        other = UserContext(run_id, run_id, role="doctor", department_id=8)
        assert await isolated_docs("验收资料", embedding, milvus, access=other, use_rerank=False) == []
        denied = await fusion.multi_channel_search("统计", llm, embedding, milvus, driver,
            db_session=db, channels=["nl2sql"], access=UserContext(run_id, run_id))
        assert "无权" in denied
        record("department_filter_and_patient_denial")
        operation = UserContext(run_id, run_id, role="operation")
        for question in ["上个月各科室问诊量", "按周拆分，仍然只看上个月"]:
            result = await run_query(question, operation, llm, db, redis)
            assert result["status"] == "success", result
            table, chart = result["table"], result["chart"]
            assert chart is not None
            assert chart["xAxis"]["data"] == [row[0] for row in table["rows"]]
            for series in chart["series"]:
                column = table["columns"].index(series["name"])
                assert series["data"] == [row[column] for row in table["rows"]]
            record("chatbi_" + question, result)
        for user, session in [(run_id, "other"), (run_id + "other", run_id)]:
            key = f"chatbi:v1:{user}:operation:None:{session}"
            assert await redis.get(key) is None
        # 同会话竞争使用真实 Redis 锁与真实 SQL，固定计划只用于可重复制造执行条件。
        plan = {"sql": "SELECT department_id, count(*) AS total FROM consultations GROUP BY department_id"}
        controlled = FakeChatModel([plan, plan])
        concurrent = await asyncio.gather(*(run_query("并发验收", operation, controlled, db, redis) for _ in range(2)))
        assert all(result["status"] == "success" for result in concurrent)
        record("chatbi_concurrency_and_isolation")
        access = SQLAccess(run_id, "doctor", 7)
        for mode in ["server_timeout", "client_timeout", "cancel"]:
            async with engine.connect() as blocker:
                transaction = await blocker.begin()
                await blocker.execute(text("LOCK TABLE consultations IN ACCESS EXCLUSIVE MODE"))
                monkeypatch.setattr(nl2sql, "SQL_TIMEOUT_SECONDS", 10 if mode == "server_timeout" else 0.2)
                task = asyncio.create_task(nl2sql.search_sql_raw("验收", FakeChatModel([plan]), db, access=access))
                if mode == "cancel":
                    await asyncio.sleep(0.08)
                    task.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await task
                else:
                    data, _ = await task
                    assert isinstance(data, str) and "超时" in data
                await transaction.rollback()
            rows, _ = await nl2sql.search_sql_raw("恢复", FakeChatModel([plan]), db, access=access)
            assert rows == [{"department_id": 7, "total": 1}], rows
            assert engine.pool.checkedout() == 0
            record(mode + "_and_recovery")
        async with engine.connect() as connection:
            with pytest.raises(Exception):
                async with connection.begin():
                    await connection.execute(text("SELECT 1/0"))
        rows, _ = await nl2sql.search_sql_raw("恢复", FakeChatModel([plan]), db, access=access)
        assert rows == [{"department_id": 7, "total": 1}]
        record("failed_transaction_recovery")
        report["sql_plans"] = plans
        # 真实账号、bcrypt、JWT 和隔离数据库；慢 Agent 仅用于确定性制造 API 超时。
        sessions = async_sessionmaker(engine, expire_on_commit=False)
        async with sessions() as session:
            session.add(Account(username=run_id, password_hash=await asyncio.to_thread(hash_password, run_id),
                                role="patient", patient_id=1))
            await session.commit()
        app = FastAPI()
        for router in [auth.router, chat.router, operations.router]:
            app.include_router(router)
        async def isolated_db():
            async with sessions() as session:
                yield session
        async def allow(_):
            return None
        class SlowAgent:
            async def ainvoke(self, *args, **kwargs):
                await asyncio.sleep(5)
            async def astream(self, *args, **kwargs):
                await asyncio.sleep(5)
                yield None
        async def slow_factory():
            return SlowAgent()
        class Inactive:
            async def is_active(self, _):
                return False
        # 用新的 Settings 构造确保 SecretStr 的类型验证。
        api_settings = type(settings)(**{**settings.model_dump(), "AUTH_JWT_SECRET": run_id * 2,
                                         "LLM_TIMEOUT_SECONDS": 0.05})
        app.dependency_overrides[get_settings] = lambda: api_settings
        app.dependency_overrides[get_db] = isolated_db
        app.dependency_overrides[get_redis_client] = lambda: redis
        app.dependency_overrides[chat.get_rate_check] = lambda: allow
        app.dependency_overrides[chat.get_supervisor_agent_factory] = lambda: slow_factory
        app.dependency_overrides[chat.get_inquiry_service] = Inactive
        monkeypatch.setattr(chat, "get_settings", lambda: api_settings)
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            login = await client.post("/api/v1/auth/login", json={"username": run_id, "password": run_id})
            assert login.status_code == 200
            headers = {"Authorization": "Bearer " + login.json()["access_token"]}
            payload = {"session_id": run_id, "message": "你好"}
            assert (await client.post("/api/v1/chat", json=payload)).status_code == 401
            assert (await client.post("/api/v1/chat", headers=headers, json={**payload,"user_id":"999"})).status_code == 403
            assert (await client.post("/api/v1/chat", headers=headers, json={**payload,"role":"doctor"})).status_code == 422
            assert (await client.post("/api/v1/operations/query", headers=headers, json=payload)).status_code == 403
            result = await client.post("/api/v1/chat", headers=headers, json=payload)
            assert result.json()["error"] == "timeout"
            result = await client.post("/api/v1/chat/stream", headers=headers, json=payload)
            events = [json.loads(line[6:]) for line in result.text.splitlines() if line.startswith("data: ")]
            assert [event["type"] for event in events] == ["error", "done"]
            assert events[0]["code"] == "timeout"
        record("real_auth_forgery_and_json_sse_timeout")
        failed = [name for name, result in report["checks"].items() if isinstance(result, dict)
                  and result.get("all_succeeded") is False]
        assert not failed, f"真实模型组合未完成：{failed}；保留原始结果，其他验收已继续执行"
    finally:
        async with driver.session() as session:
            await session.run("MATCH(n:Disease {name:$name}) DELETE n", name=run_id)
            result = await session.run("MATCH(n:Disease {name:$name}) RETURN count(n) AS total", name=run_id)
            assert (await result.single())["total"] == 0
        await driver.close()
        if await asyncio.to_thread(milvus.has_collection, run_id):
            await asyncio.to_thread(milvus.drop_collection, run_id)
        report["cleanup"]["milvus"] = not await asyncio.to_thread(milvus.has_collection, run_id)
        await asyncio.to_thread(milvus.close)
        keys = [key async for key in redis.scan_iter(match=f"chatbi:v1:{run_id}*")]
        if keys:
            await redis.delete(*keys)
        report["cleanup"]["redis"] = not [key async for key in redis.scan_iter(match=f"chatbi:v1:{run_id}*")]
        await redis.aclose()
        registry = await get_registry()
        await registry.redis.delete(registry_key(run_id),registry_key(run_id)+":lock")
        await engine.dispose()
        await admin.execute(f'DROP DATABASE "{run_id}"')
        report["cleanup"]["postgres"] = not await admin.fetchval("SELECT 1 FROM pg_database WHERE datname=$1", run_id)
        await admin.close()
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
