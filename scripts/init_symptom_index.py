# scripts/init_symptom_index.py
"""
症状向量索引初始化脚本。
首次部署时执行一次，之后 Neo4j 新增症状时增量执行。

用法：
    python scripts/init_symptom_index.py
"""

import asyncio
import json

from neo4j import AsyncGraphDatabase
from pymilvus import Collection, CollectionSchema, DataType, FieldSchema, connections, utility

from src.core.config import get_settings
from src.core.llm import get_embeddings

settings = get_settings()

COLLECTION_NAME = settings.symptom_collection
EMBEDDING_DIM = settings.embedding_dimensions
MILVUS_ALIAS = "symptom_init"


def ensure_symptom_collection(alias: str) -> Collection:
    """
    确保 symptom_index collection 存在。
    已存在则直接返回，不存在则创建 Schema + 向量索引。
    """
    if utility.has_collection(COLLECTION_NAME, using=alias):
        print(f"[INFO] collection '{COLLECTION_NAME}' 已存在，跳过创建。")
        col = Collection(COLLECTION_NAME, using=alias)
        col.load()
        return col

    fields = [
        # 用症状名作为主键，天然去重，更新时直接 upsert
        FieldSchema(name="id",        dtype=DataType.VARCHAR, max_length=256, is_primary=True),
        FieldSchema(name="name",      dtype=DataType.VARCHAR, max_length=256),
        FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=EMBEDDING_DIM),
    ]
    schema = CollectionSchema(fields, description="Neo4j Symptom nodes vector index")
    col = Collection(COLLECTION_NAME, schema=schema, using=alias)
    col.create_index(
        field_name="embedding",
        index_params={
            "metric_type": "COSINE",
            "index_type": "IVF_FLAT",
            "params": {"nlist": 128},
        },
    )
    col.load()
    print(f"[INFO] collection '{COLLECTION_NAME}' 创建成功。")
    return col


async def fetch_all_symptoms(neo4j_driver) -> list[str]:
    """从 Neo4j 取出所有 Symptom 节点的名称。"""
    async with neo4j_driver.session() as session:
        result = await session.run("MATCH (s:Symptom) RETURN s.name AS name")
        records = await result.data()
    names = [r["name"] for r in records if r["name"]]
    print(f"[INFO] 从 Neo4j 获取到 {len(names)} 个症状节点。")
    return names


def get_embedding_model():
    """
    返回 Embedding 模型实例。
    项目使用 DeepSeek 兼容的 OpenAI 接口 + text-embedding-v3。
    """
    return get_embeddings()


async def build_symptom_index():
    """主流程：全量构建症状向量索引。"""
    neo4j_driver = None
    try:
        # 1. 连接 Milvus
        connections.connect(
            alias=MILVUS_ALIAS,
            host=settings.MILVUS_HOST,
            port=settings.MILVUS_PORT,
        )
        col = ensure_symptom_collection(MILVUS_ALIAS)

        # 2. 连接 Neo4j，获取所有症状名
        neo4j_driver = AsyncGraphDatabase.driver(
            settings.NEO4J_URI,
            auth=(settings.NEO4J_USER, settings.NEO4J_PASSWORD),
        )
        symptom_names = await fetch_all_symptoms(neo4j_driver)

        if not symptom_names:
            print("[WARN] Neo4j 中没有 Symptom 节点，请先导入医疗数据。")
            return

        # 3. 已有主键不再调用 Embedding API。
        # DashScope Text Embedding 单次最多接收 20 条输入。
        batch_size = 20
        existing_names: set[str] = set()
        for i in range(0, len(symptom_names), 500):
            batch = symptom_names[i:i + 500]
            expr = "id in [" + ",".join(json.dumps(name, ensure_ascii=False) for name in batch) + "]"
            existing_names.update(item["id"] for item in col.query(expr=expr, output_fields=["id"]))
        missing_names = [name for name in symptom_names if name not in existing_names]
        print(f"[INFO] 已存在 {len(existing_names)} 个症状，待新增 {len(missing_names)} 个。")

        all_data = []
        if missing_names:
            embedding_model = get_embedding_model()
            for i in range(0, len(missing_names), batch_size):
                batch = missing_names[i: i + batch_size]
                embeddings = await embedding_model.aembed_documents(batch)
                all_data.extend(
                    {"id": name, "name": name, "embedding": emb}
                    for name, emb in zip(batch, embeddings)
                )
                print(f"[INFO] 已向量化 {min(i + batch_size, len(missing_names))}/{len(missing_names)}")

        if all_data:
            col.insert(all_data)
            col.flush()
        print("实体类型 | 数量")
        print(f"Symptom | {col.num_entities}")
    finally:
        if neo4j_driver is not None:
            await neo4j_driver.close()
        if connections.has_connection(MILVUS_ALIAS):
            connections.disconnect(alias=MILVUS_ALIAS)


if __name__ == "__main__":
    asyncio.run(build_symptom_index())
