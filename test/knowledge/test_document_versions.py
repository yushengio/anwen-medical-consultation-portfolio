import pytest

from src.agents.context import UserContext
from src.agents.knowledge import doc_ingestion, doc_rag


@pytest.mark.asyncio
async def test_old_permission_version_cannot_return_after_update_or_delete(monkeypatch):
    from src.agents.knowledge.document_registry import get_registry
    registry = await get_registry()
    class Embeddings:
        async def aembed_query(self, _):
            return [0.1]
        async def aembed_documents(self, values):
            return [[0.1] for _ in values]
    class Storage:
        rows = []
        def upsert(self, *, data, **kwargs):
            self.rows.extend(data)
        def search(self, **kwargs):
            return [[{"entity": row} for row in self.rows]]
    storage = Storage()
    monkeypatch.setattr(doc_ingestion, "ensure_knowledge_collection", lambda *args:None)
    await doc_ingestion.index_pages([(1,"旧版公开合成资料")], Embeddings(), storage,
        doc_name="版本合成", doc_type="sop", category="测试", acl_role="public")
    old = storage.rows.copy()
    await doc_ingestion.index_pages([(1,"新版受限合成资料")], Embeddings(), storage,
        doc_name="版本合成", doc_type="sop", category="测试", acl_role="restricted")
    storage.rows = old  # 模拟回退到保留旧集合，存储仍可能给出旧授权行。
    assert await doc_rag.search_docs_raw("合成",Embeddings(),storage,access=UserContext("u","s"),
                                       use_hybrid=False,use_rerank=False) == []
    await registry.revoke("版本合成")
    assert await registry.allowed(old) == []


@pytest.mark.asyncio
async def test_unregistered_or_pending_documents_fail_closed():
    from src.agents.knowledge.document_registry import get_registry
    registry = await get_registry()
    rows = [{"doc_name":"合成未审核","doc_id":"v1"}]
    assert await registry.allowed(rows) == []
    async with registry.update("合成未审核", "v1"):
        assert await registry.allowed(rows) == []
    assert await registry.allowed(rows) == rows
    with pytest.raises(RuntimeError):
        async with registry.update("合成未审核", "v2"):
            raise RuntimeError("合成索引失败")
    assert await registry.allowed(rows) == []


@pytest.mark.asyncio
async def test_empty_update_does_not_leave_old_version_active():
    from src.agents.knowledge.document_registry import get_registry
    registry = await get_registry()
    async with registry.update("合成空文档", "old"):
        pass
    assert await doc_ingestion.index_pages([],None,None,doc_name="合成空文档",doc_type="sop",category="测试") == 0
    assert await registry.allowed([{"doc_name":"合成空文档","doc_id":"old"}]) == []
