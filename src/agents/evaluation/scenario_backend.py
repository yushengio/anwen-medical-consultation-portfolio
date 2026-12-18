"""同一组场景在离线依赖替身或真实服务中的执行适配器。"""

import asyncio
import json
from pathlib import Path
from unittest.mock import patch

from src.agents.context import UserContext
from src.agents.evaluation.scenario_fixtures import (
    MemoryNeo4j,
    MemorySQL,
    ScenarioModel,
    inquiry_deps,
)
from src.agents.inquiry.service import InquiryService
from src.agents.knowledge import doc_rag
from src.agents.knowledge.evidence import answer_from_evidence, doc_evidence
from src.agents.knowledge.graph_rag import search_graph
from src.agents.knowledge.nl2sql import search_sql_raw
from src.agents.knowledge.prescription_review import PostgresCatalog, TrustedCatalog, review_prescription_result
from src.agents.knowledge.sql_policy import SQLAccess
from src.agents.operations import format_table, run_query
from src.agents.reports.analysis import analyze_pages
from src.agents.reports.parsing import parse_report


class FixtureCatalog:
    async def load(self, names):
        path = Path(__file__).resolve().parents[3] / "data/prescription/dailymed-sample-v1.json"
        return TrustedCatalog.model_validate_json(await asyncio.to_thread(path.read_bytes))


class FixtureEmbeddings:
    async def aembed_query(self, text):
        return [1.0, 0.0, 0.0]


class FixtureMilvus:
    def search(self, **kwargs):
        return [[{"distance": 1.0, "entity": {
            "doc_name": "离线合成说明", "source_uri": "synthetic-scenario-doc", "page_number": 1,
            "parent_id": "p1", "text": "菌斑性龈炎可表现为牙龈出血。感冒可表现为流涕。复方三七补血胶囊范本规定孕妇禁用。",
        }}]]


class FixtureRegistry:
    async def allowed(self, hits):
        return hits


async def fixture_registry():
    return FixtureRegistry()


async def run_scenario(case: dict, mode: str, run_id: str) -> dict:
    """路由按显式业务入口选取；不将入口选择冒充 Supervisor 意图识别准确率。"""
    if mode not in {"offline", "integration"}:
        raise ValueError("未知场景运行模式")
    offline = mode == "offline"
    workflow = case["workflow"]
    ctx = UserContext("eval_synthetic", f"{run_id}_{case['id']}", role=case.get("role", "patient"))
    model = ScenarioModel() if offline else None
    redis = None
    if offline:
        from fakeredis.aioredis import FakeRedis

        redis = FakeRedis()
    else:
        from src.core.llm import get_chat_model

        model = get_chat_model("fast", temperature=0)
    output = {"route": workflow, "department": None, "emergency": False,
              "entry_selection": "explicit_workflow", "mode": mode}
    try:
        if workflow == "inquiry":
            if offline:
                deps = inquiry_deps(redis)
            else:
                from src.agents.inquiry.deps import get_inquiry_deps

                deps = await asyncio.to_thread(get_inquiry_deps)
            service = InquiryService(deps)
            turns = []
            try:
                for index, message in enumerate(case["inputs"]):
                    if offline:
                        previous = await service.get_state(ctx)
                        model = deps.llm_fast
                        model.text = message
                        model.pending = previous.pending_ask_symptoms if previous else []
                    result = await service.handle_turn(ctx, message, start=index == 0)
                    turns.append({"phase": result.phase.value, "reply": result.reply, "trace": result.trace,
                                  "finished": result.finished})
                    if result.finished:
                        break
                state = result.state
                output.update(turns=turns, phases=[turn["phase"] for turn in turns],
                              finished=result.finished, phase=result.phase.value,
                              department=state.result.department or None if state.result else None,
                              emergency=bool(state.result and state.result.urgency_level == "emergency"),
                              consultation_id=state.consultation_id, confirmed_symptoms=state.confirmed_symptoms,
                              active=await service.is_active(ctx), reply="\n".join(turn["reply"] for turn in turns))
            finally:
                await service.store.clear(ctx)
            return output

        question = case["inputs"][0]
        if offline:
            model.text = question
        if workflow == "prescription":
            catalog = FixtureCatalog() if offline else PostgresCatalog()
            review = await review_prescription_result(question, model, catalog)
            output.update(review.model_dump(mode="json"))
            output["checks"] = {check.check: check.model_dump(mode="json") for check in review.checks}
            output["service_failed"] = any(check.status == "execution_failed" for check in review.checks)
        elif workflow == "report":
            pages = await parse_report("synthetic-report.txt", question.encode("utf-8"))
            output.update(await analyze_pages(pages, model))
        elif workflow in {"doc_rag", "drug"}:
            if offline:
                with patch.object(doc_rag, "get_registry", fixture_registry):
                    hits = await doc_rag.search_docs_raw(question, FixtureEmbeddings(), FixtureMilvus(),
                                                       access=ctx, use_hybrid=False, use_rerank=False)
            else:
                from pymilvus import MilvusClient

                from src.core.config import get_settings
                from src.core.llm import get_embeddings

                settings = get_settings()
                client = await asyncio.to_thread(MilvusClient, uri=f"http://{settings.MILVUS_HOST}:{settings.MILVUS_PORT}")
                try:
                    hits = await doc_rag.search_docs_raw(question, get_embeddings(), client,
                                                       llm=model, access=ctx, use_hyde=False)
                finally:
                    await asyncio.to_thread(client.close)
            trace = {}
            answer = await answer_from_evidence(question, doc_evidence(hits), model, ctx.role, trace=trace)
            output.update(answer=answer, sources=[hit["source_uri"] for hit in hits], trace=trace,
                          service_failed=trace.get("hallucination_audit", {}).get("status") == "verification_failed"
                          or any(hit.get("retrieval_status", {}).get("reranker") == "failed" for hit in hits))
        elif workflow == "graph_rag":
            if offline:
                driver = MemoryNeo4j()
            else:
                from src.infra.neo4j_client import get_neo4j_driver

                driver = get_neo4j_driver()
            output["answer"] = await search_graph(question, driver, model, ctx.role)
            output["service_failed"] = "核验失败" in output["answer"]
        elif workflow in {"nl2sql", "chatbi"}:
            if offline:
                output.update(await query_scenario(case, ctx, model, MemorySQL(), redis, offline=True))
            else:
                from src.infra.database import AsyncSessionLocal
                from src.infra.redis_cache import get_redis_client

                async with AsyncSessionLocal() as db:
                    output.update(await query_scenario(case, ctx, model, db, await get_redis_client(), offline=False))
        else:
            raise ValueError("没有场景执行器")
        return output
    finally:
        if offline and redis is not None:
            await redis.aclose()


async def query_scenario(case, ctx, model, db, redis, *, offline):
    turns, previous_seen = [], False
    key = f"chatbi:v1:{ctx.user_id}:{ctx.role}:{ctx.department_id}:{ctx.session_id}"
    try:
        for question in case["inputs"]:
            if offline:
                model.text = question
            if case["workflow"] == "chatbi":
                raw = await redis.get(key)
                previous_seen = previous_seen or bool(raw)
                result = await run_query(question, ctx, model, db, redis, trace_enabled=True)
            else:
                rows, sql = await search_sql_raw(question, model, db, access=SQLAccess(ctx.user_id, ctx.role, ctx.department_id))
                result = {"status": "failed", "message": rows} if isinstance(rows, str) else {
                    "status": "success", "table": format_table(rows), "sql": sql,
                }
            turns.append(result)
            if result["status"] in {"failed", "timeout"}:
                break
        return {**turns[-1], "turns": turns, "previous_seen": previous_seen,
                "service_failed": turns[-1]["status"] in {"failed", "timeout"},
                "history": json.loads(await redis.get(key)) if await redis.get(key) else None}
    finally:
        await redis.delete(key, key + ":lock")
