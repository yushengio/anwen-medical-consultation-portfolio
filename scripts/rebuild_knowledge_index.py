"""按经过复核的文件清单重建版本化知识集合。"""
import argparse
import asyncio
import hashlib
import json
import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, TypeAdapter, model_validator
from pymilvus import MilvusClient

from src.agents.knowledge.doc_ingestion import ingest_file
from src.core.config import get_settings
from src.core.llm import get_embeddings


class Entry(BaseModel):
    path: str
    doc_type: Literal["guideline", "drug_instruction", "sop", "literature"]
    category: str = Field(max_length=30)
    scope: Literal["restricted", "public", "patient", "doctor", "pharmacist", "operation"] = "restricted"
    department_id: int = Field(default=0, ge=0)
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    approved_by: str = ""
    approval_note: str = ""

    @model_validator(mode="after")
    def check_department(self):
        if (self.scope == "doctor") != (self.department_id > 0):
            raise ValueError("科室编号与范围不匹配")
        if self.scope != "restricted" and (not self.approved_by.strip() or not self.approval_note.strip()):
            raise ValueError("非受限资料须记录显式授权人和授权依据")
        return self


async def preview(manifest: Path) -> list[tuple[Entry, Path]]:
    entries = TypeAdapter(list[Entry]).validate_json(await asyncio.to_thread(manifest.read_bytes))
    files, names = [], set()
    for entry in entries:
        path = await asyncio.to_thread((manifest.parent / entry.path).resolve, strict=True)
        if path.name in names:
            raise ValueError("文档名是稳定标识，清单中不能重复")
        names.add(path.name)
        if hashlib.sha256(await asyncio.to_thread(path.read_bytes)).hexdigest() != entry.sha256:
            raise ValueError("文件与授权时的内容哈希不同，请重新审核")
        files.append((entry, path))
    return files


async def rebuild(manifest: Path, collection: str, strategy: str, report_path: Path | None = None) -> int:
    settings = get_settings()
    if collection in {settings.KNOWLEDGE_COLLECTION, settings.knowledge_collection}:
        raise ValueError("迁移必须使用新版本集合，不能写入默认原集合")
    files = await preview(manifest)
    fingerprint = hashlib.sha256((await asyncio.to_thread(manifest.read_bytes)) + strategy.encode()).hexdigest()
    report_path = report_path or Path("output/migrations") / (collection + ".json")
    def load_report():
        if report_path.exists():
            report = json.loads(report_path.read_bytes())
            if report["fingerprint"] != fingerprint or report["collection"] != collection:
                raise ValueError("报告与授权清单不一致，必须使用新集合和新报告")
            return report
        return {"collection":collection,"fingerprint":fingerprint,"entries":{},"status":"pending",
                "embedding":settings.embedding_model_id,"dimensions":settings.embedding_dimensions}
    report = await asyncio.to_thread(load_report)
    if report["embedding"] != settings.embedding_model_id or report["dimensions"] != settings.embedding_dimensions:
        raise ValueError("恢复时不能切换嵌入模型")
    async def save():
        def write():
            report_path.parent.mkdir(parents=True, exist_ok=True)
            temporary = report_path.with_suffix(".pending")
            temporary.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
            temporary.replace(report_path)
        await asyncio.to_thread(write)
    embeddings = get_embeddings()
    client = await asyncio.to_thread(MilvusClient, uri=f"http://{settings.MILVUS_HOST}:{settings.MILVUS_PORT}")
    total = sum(value.get("chunks",0) for value in report["entries"].values() if value["status"] == "completed")
    try:
        if not report_path.exists() and await asyncio.to_thread(client.has_collection, collection):
            raise ValueError("目标集合已经存在且没有匹配的迁移报告")
        await save()
        for entry, path in files:
            if report["entries"].get(entry.path,{}).get("status") == "completed":
                continue  # 恢复不会重新激活后来已撤权的条目。
            state = report["entries"][entry.path] = {"status":"running", "sha256":entry.sha256,"scope":entry.scope}
            await save()
            try:
                chunks = await ingest_file(
                    str(path), path.name, entry.doc_type, entry.category, embeddings, client,
                    acl_role=entry.scope, acl_department_id=entry.department_id, source_uri="manifest:" + entry.path,
                    collection_name=collection, strategy=strategy)
                state.update(status="completed",chunks=chunks)
                total += chunks
            except BaseException as error:
                state.update(status="failed",error_type=type(error).__name__)
                report["status"] = "failed"
                await save()
                raise
            await save()
        report["status"] = "completed"
        await save()
    finally:
        await asyncio.to_thread(client.close)
    return total


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--collection", required=True)
    parser.add_argument("--strategy", choices=["parent_child", "fixed"], default="parent_child")
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    if not re.fullmatch(r"knowledge_docs_hybrid_[a-zA-Z0-9_]{1,50}", args.collection):
        parser.error("目标集合须使用 knowledge_docs_hybrid_ 前缀")
    if args.preview:
        files = asyncio.run(preview(args.manifest))
        print(json.dumps([{"name":path.name, **entry.model_dump()} for entry,path in files],ensure_ascii=False,indent=2))
    else:
        print(f"已索引 {asyncio.run(rebuild(args.manifest, args.collection, args.strategy,args.report))} 个分块")


if __name__ == "__main__":
    main()
