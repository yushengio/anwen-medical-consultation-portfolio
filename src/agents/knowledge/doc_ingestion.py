"""带来源和权限的版本化文档索引。"""
import asyncio
import hashlib
import json
from pathlib import Path

from langchain_core.embeddings import Embeddings
from loguru import logger
from pymilvus import DataType, Function, FunctionType, MilvusClient
from sqlalchemy import select

from src.agents.knowledge.document_registry import get_registry
from src.core.config import get_settings
from src.modules.medical.model import Drug, DrugDetail
from src.rag.config import ChunkingConfig
from src.rag.ingestion.chunkers import get_chunker

COLLECTION_NAME = get_settings().knowledge_collection
EMBED_BATCH_SIZE = 50


def ensure_knowledge_collection(milvus_client: MilvusClient, collection_name: str = COLLECTION_NAME) -> None:
    if milvus_client.has_collection(collection_name):
        return
    schema = MilvusClient.create_schema(auto_id=False)
    for name, length in {
        "id": 96, "doc_id": 64, "doc_name": 256, "doc_type": 50, "category": 100,
        "acl_role": 16, "source_uri": 2048, "parent_id": 96, "parent_text": 65535,
    }.items():
        schema.add_field(name, DataType.VARCHAR, max_length=length, is_primary=name == "id")
    for name in ("page_number", "chunk_index", "acl_department_id"):
        schema.add_field(name, DataType.INT64)
    schema.add_field("text", DataType.VARCHAR, max_length=65535, enable_analyzer=True, analyzer_params={"type": "chinese"})
    schema.add_field("embedding", DataType.FLOAT_VECTOR, dim=get_settings().embedding_dimensions)
    schema.add_field("sparse_embedding", DataType.SPARSE_FLOAT_VECTOR)
    schema.add_function(Function(
        name="doc_bm25", input_field_names=["text"],
        output_field_names=["sparse_embedding"], function_type=FunctionType.BM25,
    ))
    indexes = MilvusClient.prepare_index_params()
    indexes.add_index(field_name="embedding", metric_type="COSINE", index_type="AUTOINDEX")
    indexes.add_index(field_name="sparse_embedding", metric_type="BM25", index_type="SPARSE_INVERTED_INDEX")
    milvus_client.create_collection(
        collection_name=collection_name, schema=schema, index_params=indexes, consistency_level="Strong",
    )


async def _parse_with_mineru(file_path: str, file_name: str) -> str | None:
    from src.agents.knowledge.mineru_client import parse_document

    try:
        return await parse_document(file_path, file_name)
    except Exception as error:
        logger.warning("文档解析回退 | type={}", type(error).__name__)
        return None


def _parse_with_llamaindex(file_path: str) -> list[tuple[int, str]]:
    from llama_index.core import SimpleDirectoryReader

    documents = SimpleDirectoryReader(input_files=[file_path]).load_data()
    result = []
    for document in documents:
        try:
            page = int(document.metadata.get("page_label", 0))
        except (TypeError, ValueError):
            page = 0
        result.append((page, document.text))
    return result


async def index_pages(
    pages: list[tuple[int, str]],
    embedding_model: Embeddings,
    milvus_client: MilvusClient,
    *,
    doc_name: str,
    doc_type: str,
    category: str,
    acl_role: str = "restricted",
    acl_department_id: int = 0,
    source_uri: str = "",
    collection_name: str = COLLECTION_NAME,
    strategy: str = "parent_child",
) -> int:
    if strategy not in {"parent_child", "fixed"}:
        raise ValueError("索引分块策略无效")
    config = ChunkingConfig(strategy=strategy)
    stable_key = json.dumps(
        [doc_name, doc_type, category, acl_role, acl_department_id, source_uri, strategy, pages],
        ensure_ascii=False,
    )
    doc_id = hashlib.sha256(stable_key.encode()).hexdigest()
    chunker = get_chunker(config)
    rows = []
    for page_index, (page, text) in enumerate(pages):
        for chunk in chunker.chunk(text):
            index = len(rows)
            parent_index = chunk.metadata.get("parent_index", chunk.metadata["chunk_index"])
            rows.append({
                "id": f"{doc_id}_{index}", "doc_id": doc_id, "doc_name": doc_name,
                "doc_type": doc_type, "category": category, "acl_role": acl_role,
                "acl_department_id": acl_department_id, "page_number": page, "chunk_index": index,
                "text": chunk.text, "parent_id": f"{doc_id}_{page_index}_{parent_index}",
                "parent_text": chunk.metadata.get("parent_text", chunk.text), "source_uri": source_uri,
            })
    if not rows:
        await (await get_registry()).revoke(doc_name)
        return 0
    async with (await get_registry()).update(doc_name, doc_id):
        for start in range(0, len(rows), EMBED_BATCH_SIZE):
            batch = rows[start:start + EMBED_BATCH_SIZE]
            vectors = await embedding_model.aembed_documents([row["text"] for row in batch])
            for row, vector in zip(batch, vectors, strict=True):
                row["embedding"] = vector
        await asyncio.to_thread(ensure_knowledge_collection, milvus_client, collection_name)
        for start in range(0, len(rows), 1000):
            await asyncio.to_thread(milvus_client.upsert, collection_name=collection_name, data=rows[start:start + 1000])
    return len(rows)


async def ingest_file(
    file_path: str,
    doc_name: str,
    doc_type: str,
    category: str,
    embedding_model: Embeddings,
    milvus_client: MilvusClient,
    *,
    acl_role: str = "restricted",
    acl_department_id: int = 0,
    source_uri: str = "",
    collection_name: str = COLLECTION_NAME,
    strategy: str = "parent_child",
) -> int:
    path = Path(file_path)
    if path.suffix.lower() in {".txt", ".md"}:
        pages = [(0, await asyncio.to_thread(path.read_text, encoding="utf-8-sig"))]
    else:
        markdown = await _parse_with_mineru(file_path, doc_name)
        pages = [(0, markdown)] if markdown and markdown.strip() else await asyncio.to_thread(
            _parse_with_llamaindex, file_path,
        )
    return await index_pages(
        pages, embedding_model, milvus_client, doc_name=doc_name, doc_type=doc_type, category=category,
        acl_role=acl_role, acl_department_id=acl_department_id, source_uri=source_uri,
        collection_name=collection_name, strategy=strategy,
    )


async def ingest_drug_instructions(embedding_model: Embeddings, milvus_client: MilvusClient, db_session) -> int:
    result = await db_session.execute(
        select(Drug.id, Drug.name, DrugDetail.full_instruction)
        .join(DrugDetail, Drug.id == DrugDetail.drug_id)
        .where(DrugDetail.full_instruction.isnot(None))
    )
    total = 0
    for drug_id, name, instruction in result.all():
        total += await index_pages(
            [(0, instruction)], embedding_model, milvus_client,
            doc_name=f"{name}说明书", doc_type="drug_instruction", category="药剂科",
            acl_role="pharmacist", source_uri=f"postgres:drug_details:{drug_id}",
        )
    return total
