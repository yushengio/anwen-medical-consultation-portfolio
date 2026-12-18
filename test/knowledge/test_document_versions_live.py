import asyncio
import hashlib
import json
from uuid import uuid4

import pytest
from pymilvus import MilvusClient

from scripts.rebuild_knowledge_index import preview, rebuild
from src.agents.context import UserContext
from src.agents.knowledge.doc_ingestion import index_pages
from src.agents.knowledge.doc_rag import search_docs_raw
from src.agents.knowledge.document_registry import get_registry, registry_key
from src.core.config import get_settings
from src.core.llm import get_embeddings


@pytest.mark.integration
@pytest.mark.asyncio
async def test_real_migration_revoke_and_old_collection_rollback(tmp_path):
    settings, embedding = get_settings(), get_embeddings()
    uid = uuid4().hex
    original, target = "knowledge_docs_hybrid_old_"+uid, "knowledge_docs_hybrid_new_"+uid
    path = tmp_path / (uid+".txt")
    path.write_text("这是用于工程迁移验收的合成资料。",encoding="utf-8")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps([{"path":path.name,"doc_type":"sop","category":"测试","scope":"doctor",
        "department_id":7,"sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
        "approved_by":"自动化验收生成器","approval_note":"仅授权本测试新创建的合成资料供测试科室7访问"}]),encoding="utf-8")
    client = await asyncio.to_thread(MilvusClient,uri=f"http://{settings.MILVUS_HOST}:{settings.MILVUS_PORT}")
    registry = await get_registry()
    try:
        await index_pages([(1,"旧版本公开合成资料")],embedding,client,doc_name=path.name,doc_type="sop",
                          category="测试",acl_role="public",collection_name=original)
        assert len(await preview(manifest)) == 1
        report = tmp_path / "migration.json"
        count = await rebuild(manifest,target,"parent_child",report)
        assert count > 0
        assert await rebuild(manifest,target,"parent_child",report) == count
        for role,department,allowed in [("patient",None,False),("doctor",7,True),("doctor",8,False),("pharmacist",None,False)]:
            rows = await search_docs_raw("合成迁移资料",embedding,client,collection_name=target,use_rerank=False,
                                        access=UserContext(uid,uid,role=role,department_id=department))
            assert bool(rows) is allowed
        patient = UserContext(uid,uid)
        assert await search_docs_raw("合成",embedding,client,collection_name=original,access=patient,use_rerank=False) == []
        await registry.revoke(path.name)
        await rebuild(manifest,target,"parent_child",report)
        doctor = UserContext(uid,uid,role="doctor",department_id=7)
        for collection in [original,target]:
            assert await search_docs_raw("合成",embedding,client,collection_name=collection,access=doctor,use_rerank=False) == []
        assert await asyncio.to_thread(client.has_collection,original)
    finally:
        for collection in [original,target]:
            if await asyncio.to_thread(client.has_collection,collection):
                await asyncio.to_thread(client.drop_collection,collection)
            assert not await asyncio.to_thread(client.has_collection,collection)
        await asyncio.to_thread(client.close)
        await registry.redis.delete(registry_key(path.name),registry_key(path.name)+":lock")
