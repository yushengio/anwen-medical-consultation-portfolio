import hashlib
import json

import pytest

from scripts import rebuild_knowledge_index as migration


@pytest.mark.asyncio
async def test_preview_requires_explicit_authorization_and_matches_content(tmp_path):
    path = tmp_path / "合成.txt"
    path.write_text("软件测试资料",encoding="utf-8")
    manifest = tmp_path / "manifest.json"
    entry = {"path":path.name,"doc_type":"sop","category":"测试","sha256":hashlib.sha256(path.read_bytes()).hexdigest()}
    manifest.write_text(json.dumps([entry]),encoding="utf-8")
    assert (await migration.preview(manifest))[0][0].scope == "restricted"
    entry["scope"] = "public"
    manifest.write_text(json.dumps([entry]),encoding="utf-8")
    with pytest.raises(ValueError):
        await migration.preview(manifest)
    entry.update(approved_by="工程测试授权",approval_note="本人创建的合成测试资料")
    manifest.write_text(json.dumps([entry]),encoding="utf-8")
    assert len(await migration.preview(manifest)) == 1
    path.write_text("内容已改变",encoding="utf-8")
    with pytest.raises(ValueError):
        await migration.preview(manifest)


@pytest.mark.asyncio
async def test_migration_resumes_failed_entry_without_regranting_completed(tmp_path,monkeypatch):
    entries = []
    for name in ["first.txt","second.txt"]:
        path = tmp_path / name
        path.write_text("合成软件测试",encoding="utf-8")
        entries.append({"path":name,"doc_type":"sop","category":"测试","sha256":hashlib.sha256(path.read_bytes()).hexdigest()})
    manifest, report = tmp_path / "manifest.json", tmp_path / "report.json"
    manifest.write_text(json.dumps(entries),encoding="utf-8")
    class Client:
        def __init__(self,**kwargs):
            pass
        def has_collection(self,*args):
            return False
        def close(self):
            pass
    monkeypatch.setattr(migration,"MilvusClient",Client)
    monkeypatch.setattr(migration,"get_embeddings",lambda:None)
    calls = []
    async def ingest(path,*args,**kwargs):
        calls.append(path)
        if len(calls) == 2:
            raise RuntimeError("合成失败")
        return 3
    monkeypatch.setattr(migration,"ingest_file",ingest)
    with pytest.raises(RuntimeError):
        await migration.rebuild(manifest,"knowledge_docs_hybrid_ext06_test","fixed",report)
    assert json.loads(report.read_bytes())["status"] == "failed"
    assert await migration.rebuild(manifest,"knowledge_docs_hybrid_ext06_test","fixed",report) == 6
    assert len(calls) == 3
    assert await migration.rebuild(manifest,"knowledge_docs_hybrid_ext06_test","fixed",report) == 6
    assert len(calls) == 3
