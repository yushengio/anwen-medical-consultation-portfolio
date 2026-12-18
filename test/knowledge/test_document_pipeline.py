import pytest

from src.agents.context import UserContext
from src.agents.knowledge import doc_ingestion, doc_rag


class Embedding:
    async def aembed_documents(self, texts):
        return [[0.4, 0.2] for text in texts]

    async def aembed_query(self, text):
        return [0.4, 0.2]


@pytest.mark.asyncio
async def test_index_parent_child_acl_and_idempotent_rebuild(monkeypatch):
    class Index:
        def __init__(self):
            self.rows = {}

        def upsert(self, *, collection_name, data):
            assert collection_name == "test_knowledge_gap04"
            self.rows.update({row["id"]: row for row in data})

    monkeypatch.setattr(doc_ingestion, "ensure_knowledge_collection", lambda *a, **k: None)
    store = Index()
    fields = {
        "doc_name": "演示资料", "doc_type": "guideline", "category": "演示",
        "acl_role": "doctor", "acl_department_id": 7, "source_uri": "fixture:demo",
    }
    pages = [(3, "用于技术测试的分块文本。" * 140)]
    for _ in range(2):
        count = await doc_ingestion.index_pages(
            pages, Embedding(), store, collection_name="test_knowledge_gap04", **fields,
        )
        assert count > 1
        assert len(store.rows) == count
    assert all(row["page_number"] == 3 and row["source_uri"] == "fixture:demo" for row in store.rows.values())
    assert all(row["acl_department_id"] == 7 and row["acl_role"] == "doctor" for row in store.rows.values())
    assert any(row["text"] != row["parent_text"] for row in store.rows.values())
    assert len({row["parent_id"] for row in store.rows.values()}) < count


@pytest.mark.asyncio
async def test_hybrid_uses_acl_in_both_rankings_and_returns_parent():
    from src.agents.knowledge.document_registry import get_registry
    async with (await get_registry()).update("来源", "fixture-version"):
        pass
    class Index:
        def hybrid_search(self, *, reqs, ranker, output_fields, **kwargs):
            assert [r.anns_field for r in reqs] == ["embedding", "sparse_embedding"]
            assert reqs[0].expr == reqs[1].expr
            assert "acl_department_id == 7" in reqs[0].expr and 'doc_type == "guideline"' in reqs[0].expr
            assert "parent_text" in output_fields and "source_uri" in output_fields
            return [[{
                "distance": 0.2, "entity": {
                    "parent_id": "parent-1", "parent_text": "授权父块", "text": "子块",
                    "doc_name": "来源", "doc_id": "fixture-version", "page_number": 4, "source_uri": "fixture:source",
                },
            }]]

    result = await doc_rag.search_docs_raw(
        "测试", Embedding(), Index(), doc_type="guideline",
        access=UserContext("1", "s", role="doctor", department_id=7),
    )
    assert result[0]["text"] == "授权父块" and result[0]["page_number"] == 4


@pytest.mark.asyncio
async def test_hybrid_dependency_error_is_not_an_empty_success(fake_llm):
    class Index:
        def hybrid_search(self, **kwargs):
            raise ConnectionError("storage detail")

    result = await doc_rag.search_docs(
        "测试", Embedding(), Index(), fake_llm([]), use_hyde=False, access=UserContext("1", "s"),
    )
    assert "核验失败" in result and "storage detail" not in result
