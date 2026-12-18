from types import SimpleNamespace

import pytest

from src.agents.inquiry.service import InquiryService
from src.agents.inquiry.state import InquiryPhase, PatientContext


@pytest.mark.asyncio
async def test_inquiry_service_reads_and_writes_deterministic_memory(monkeypatch):
    class Store:
        def __init__(self):
            self.memory = {}
            self.state = None
        async def acquire_lock(self, ctx): return "token"
        async def release_lock(self, ctx, token): pass
        async def load(self, ctx): return self.state
        async def save(self, ctx, state): self.state = state
        async def clear(self, ctx): self.state = None

    class Memory:
        async def read(self, user_id): return self.values.get(user_id, [])
        async def write(self, user_id, values): self.values.setdefault(user_id, []).extend(values)
        values = {}

    store, memory = Store(), Memory()
    async def run(state, message, deps):
        return state.model_copy(update={
            "phase": InquiryPhase.END,
            "patient_context": PatientContext(patient_id=4, allergy_history=["青霉素"],
                                               medical_history=["高血压"], long_term_memories=["青霉素过敏"]),
        })
    monkeypatch.setattr("src.agents.inquiry.service.run_inquiry_turn", run)
    service = InquiryService(SimpleNamespace(session_store=store, memory_store=memory))
    result = await service.handle_turn(
        SimpleNamespace(user_id="user-a", patient_id=4, session_id="s"), "测试", start=True,
    )
    assert result.finished and memory.values["user-a"] == ["青霉素过敏", "高血压"]
    await service.handle_turn(SimpleNamespace(user_id="user-a", patient_id=4, session_id="s2"), "测试", start=True)
    assert memory.values["user-a"] == ["青霉素过敏", "高血压"]
    assert await memory.read("user-b") == []

@pytest.mark.asyncio
async def test_inquiry_uses_only_trusted_health_fields_and_ignores_message_memory():
    from langgraph.store.memory import InMemoryStore

    from src.agents.context import UserContext
    from src.agents.inquiry.memory import MemoryAdapter

    memory = MemoryAdapter(lambda: InMemoryStore())
    await memory.write("12", ["测试病", "13912345678", "测试过敏"])
    await memory.write("12", ["测试病"])
    assert set(await memory.read("12")) == {"测试病", "测试过敏"}
    assert await memory.read("123") == []
    assert UserContext("12", "s").user_id == "12"


async def test_milvus_store_search_and_namespace_protocol(monkeypatch):
    import json
    from types import SimpleNamespace

    from src.infra import milvus_store

    rows = [
        {"id": "1", "namespace": "users/7/health", "key": "a", "created_at": 10, "value_json": json.dumps({"kind": "history"})},
        {"id": "2", "namespace": "users/70/health", "key": "a", "created_at": 10, "value_json": json.dumps({"kind": "history"})},
    ]

    class Collection:
        def query(self, **kwargs):
            assert 'namespace == "users/7"' in kwargs["expr"]
            return rows

        def query_iterator(self, **kwargs):
            pages = iter([rows, []])
            return SimpleNamespace(next=lambda: next(pages), close=lambda: None)

    monkeypatch.setattr(milvus_store, "_ensure_collection", lambda *args: Collection())
    store = milvus_store.MilvusStore("offline", None)
    items = await store.asearch(("users", "7"), filter={"kind": "history"})
    assert [item.namespace for item in items] == [("users", "7", "health")]
    assert await store.alist_namespaces(prefix=("users", "*"), suffix=("health",), max_depth=2) == [
        ("users", "7"), ("users", "70"),
    ]
