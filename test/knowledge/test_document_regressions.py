"""覆盖存储分页及文档连接生命周期。"""
import json
from io import BytesIO
from types import SimpleNamespace

import pytest
from fastapi import UploadFile

from src.infra import milvus_store


@pytest.mark.asyncio
async def test_memory_filter_is_applied_before_pagination_and_closes_iterator(monkeypatch):
    rows = [
        {"namespace": "users/7/health", "key": f"k{index:03d}", "value_json": json.dumps({"kind": "history" if index >= 22 else "other"}), "created_at": 10}
        for index in range(26)
    ]
    closed = []
    class Collection:
        def query(self, **kwargs):
            return rows[:kwargs["limit"]]
        def query_iterator(self, **kwargs):
            pages = iter([rows[:20], rows[20:], []])
            return SimpleNamespace(next=lambda: next(pages), close=lambda: closed.append(True))

    monkeypatch.setattr(milvus_store, "_ensure_collection", lambda *args: Collection())
    store = milvus_store.MilvusStore("offline", None)
    found = await store.asearch(("users", "7"), filter={"kind": "history"}, offset=1, limit=1)
    assert [item.key for item in found] == ["k023"]
    assert closed == [True]


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["list", "delete", "upload"])
async def test_document_client_closed_after_success_or_cancel(monkeypatch, action):
    from src.api.routers import knowledge
    from src.core.auth import Principal

    closed = []
    class Client:
        def close(self):
            closed.append(True)
        def query(self, **kwargs):
            return []
        def delete(self, **kwargs):
            return {}

    client = Client()
    monkeypatch.setattr(knowledge, "_get_deps", lambda: (None, client))
    monkeypatch.setattr(knowledge, "ensure_knowledge_collection", lambda *args: None)
    monkeypatch.setattr(knowledge, "minio_upload", lambda *args: None)
    async def ingest(**kwargs):
        return 2
    monkeypatch.setattr(knowledge, "ingest_file", ingest)
    user = Principal("1", "operation")
    if action == "list":
        await knowledge.list_documents(user=user)
    elif action == "delete":
        await knowledge.delete_document("test-doc", user=user)
    else:
        await knowledge.upload_document(file=UploadFile(filename="test.txt", file=BytesIO(b"test")),
            doc_type="sop", category="test", scope="restricted", department_id=0, user=user, db=None)
    assert closed == [True]


@pytest.mark.asyncio
async def test_vector_search_expands_candidates_before_filtering(monkeypatch):
    rows = [
        SimpleNamespace(entity={"namespace": "users/7/health", "key": str(index),
                        "value_json": json.dumps({"kind": "history" if index == 22 else "other"}),
                        "created_at": 10}, score=1 - index / 100)
        for index in range(26)
    ]
    calls = []
    class Collection:
        def search(self, **kwargs):
            calls.append(kwargs["limit"])
            return [rows[:kwargs["limit"]]]
    class Embeddings:
        async def aembed_query(self, _):
            return [1.0]
    monkeypatch.setattr(milvus_store, "_ensure_collection", lambda *args: Collection())
    store = milvus_store.MilvusStore("offline", Embeddings())
    found = await store.asearch(("users", "7"), query="病史", filter={"kind": "history"}, limit=1)
    assert [item.key for item in found] == ["22"]
    assert len(calls) >= 2


@pytest.mark.asyncio
async def test_memory_tool_requires_explicit_original_request_and_deduplicates():
    from langchain_core.messages import HumanMessage
    from langgraph.store.memory import InMemoryStore

    from src.agents.context import UserContext
    from src.agents.tools.store_tools import save_memory

    store = InMemoryStore()
    runtime = SimpleNamespace(context=UserContext("7", "test"), store=store,
                              state={"messages": [HumanMessage(content="你好")]})
    refused = await save_memory.coroutine("青霉素过敏", runtime)
    assert "保存" not in refused or "未保存" in refused
    assert not await store.asearch(("users", "7", "memories"))
    runtime.state["messages"] = [HumanMessage(content="请记住：青霉素过敏")]
    await save_memory.coroutine("青霉素过敏", runtime)
    await save_memory.coroutine("青霉素过敏", runtime)
    assert len(await store.asearch(("users", "7", "memories"))) == 1
    runtime.state["messages"] = [HumanMessage(content="请记住：13912345678")]
    await save_memory.coroutine("13912345678", runtime)
    assert len(await store.asearch(("users", "7", "memories"))) == 1


@pytest.mark.asyncio
async def test_reranker_failure_is_preserved_in_retrieval_metadata(monkeypatch):
    import dashscope

    from src.agents.knowledge import reranker
    from src.core.config import Settings

    monkeypatch.setattr(reranker, "settings", Settings(DASHSCOPE_API_KEY="synthetic-key"))
    monkeypatch.setattr(dashscope.TextReRank, "call", lambda **kwargs: SimpleNamespace(
        status_code=400, code="Arrearage", message="private-message",
    ))
    hits = await reranker.rerank_docs("测试", [{"text":"A"},{"text":"B"}], top_k=1)
    assert hits[0]["retrieval_status"]["reranker"] == "failed"
    assert hits[0]["retrieval_status"]["code"] == "Arrearage"
    assert "private-message" not in str(hits)
