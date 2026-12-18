"""核验 PostgreSQL、Neo4j、Milvus 与演示数据的一致性。"""

from __future__ import annotations

import argparse

import psycopg2
from minio import Minio
from neo4j import GraphDatabase
from pymilvus import Collection, connections
from redis import Redis

from src.core.config import get_settings


def _check(label: str, condition: bool, detail: str = "") -> bool:
    print(f"{'通过' if condition else '失败'} | {label}" + (f" | {detail}" if detail else ""))
    return condition


def verify_data(skip_embedding: bool = False) -> bool:
    settings = get_settings()
    checks: list[bool] = []
    pg = None
    graph = None
    milvus_alias = "verify_data"

    try:
        pg = psycopg2.connect(
            host=settings.DB_HOST,
            port=settings.DB_PORT,
            user=settings.DB_USER,
            password=settings.DB_PASSWORD,
            dbname=settings.DB_NAME,
        )
        with pg.cursor() as cursor:
            cursor.execute("SELECT count(*) FROM diseases")
            pg_diseases = cursor.fetchone()[0]
            cursor.execute("SELECT count(*) FROM symptoms")
            pg_symptoms = cursor.fetchone()[0]
            cursor.execute("SELECT id FROM patients WHERE id IN (1, 2, 3) ORDER BY id")
            patient_ids = [row[0] for row in cursor.fetchall()]
    except Exception as exc:
        checks.append(_check("PostgreSQL 可用且数据可读", False, str(exc)))
        return False

    try:
        graph = GraphDatabase.driver(settings.NEO4J_URI, auth=(settings.NEO4J_USER, settings.NEO4J_PASSWORD))
        graph.verify_connectivity()
        with graph.session() as session:
            neo_diseases = session.run("MATCH (n:Disease) RETURN count(n) AS count").single()["count"]
            neo_symptoms = session.run("MATCH (n:Symptom) RETURN count(n) AS count").single()["count"]
            relation_counts = {
                rel: session.run(f"MATCH ()-[r:{rel}]->() RETURN count(r) AS count").single()["count"]
                for rel in ("HAS_SYMPTOM", "BELONGS_TO", "NEED_CHECK", "ACOMPANY_WITH")
            }
            with pg.cursor() as cursor:
                cursor.execute("SELECT name FROM diseases WHERE name = '感冒'")
                row = cursor.fetchone()
                sample_disease = row[0] if row else None
                if sample_disease is None:
                    cursor.execute("SELECT name FROM diseases ORDER BY name LIMIT 1")
                    fallback = cursor.fetchone()
                    sample_disease = fallback[0] if fallback else None
            sample = None
            if sample_disease:
                sample = session.run(
                    """MATCH (d:Disease {name: $name})
                       OPTIONAL MATCH (d)-[:HAS_SYMPTOM]->(s:Symptom)
                       OPTIONAL MATCH (d)-[:BELONGS_TO]->(dep:Department)
                       OPTIONAL MATCH (d)-[:NEED_CHECK]->(c:Check)
                       RETURN collect(DISTINCT s.name) AS symptoms,
                              collect(DISTINCT dep.name) AS departments,
                              collect(DISTINCT c.name) AS checks""",
                    name=sample_disease,
                ).single()
    except Exception as exc:
        checks.append(_check("Neo4j 可用且图谱可读", False, str(exc)))
        return False

    checks.append(_check("PostgreSQL 与 Neo4j 疾病数一致且均大于 8000", pg_diseases == neo_diseases and pg_diseases > 8000, f"PostgreSQL={pg_diseases}, Neo4j={neo_diseases}"))
    checks.append(_check("PostgreSQL 与 Neo4j 症状数一致", pg_symptoms == neo_symptoms, f"PostgreSQL={pg_symptoms}, Neo4j={neo_symptoms}"))
    checks.append(_check("四类必需关系均大于 0", all(count > 0 for count in relation_counts.values()), str(relation_counts)))
    checks.append(_check("演示患者 1、2、3 均存在", patient_ids == [1, 2, 3], str(patient_ids)))
    sample_ok = bool(sample and sample["symptoms"] and sample["departments"] and sample["checks"])
    checks.append(_check("常见疾病的症状、科室、检查均有结果", sample_ok, f"疾病={sample_disease}"))

    try:
        Redis(
            host=settings.REDIS_HOST,
            port=settings.REDIS_PORT,
            password=settings.REDIS_PASSWORD or None,
            db=settings.REDIS_DB,
            socket_timeout=5,
        ).ping()
        checks.append(_check("Redis 可连接" , True))
    except Exception as exc:
        checks.append(_check("Redis 可连接", False, str(exc)))

    try:
        Minio(
            settings.MINIO_ENDPOINT,
            access_key=settings.MINIO_ACCESS_KEY,
            secret_key=settings.MINIO_SECRET_KEY,
            secure=settings.MINIO_SECURE,
        ).list_buckets()
        checks.append(_check("MinIO 可连接", True))
    except Exception as exc:
        checks.append(_check("MinIO 可连接", False, str(exc)))

    try:
        connections.connect(alias=milvus_alias, host=settings.MILVUS_HOST, port=settings.MILVUS_PORT)
        if skip_embedding:
            checks.append(_check("Milvus 症状索引数量与症状表一致", True, "--skip-embedding，跳过该项"))
        else:
            milvus_count = Collection("symptom_index", using=milvus_alias).num_entities
            checks.append(
                _check(
                    "Milvus 症状索引数量与症状表一致",
                    milvus_count == pg_symptoms,
                    f"Milvus={milvus_count}, PostgreSQL={pg_symptoms}",
                )
            )
    except Exception as exc:
        checks.append(_check("Milvus 可连接且症状索引可读", False, str(exc)))
    finally:
        if connections.has_connection(milvus_alias):
            connections.disconnect(alias=milvus_alias)
        if graph:
            graph.close()
        if pg:
            pg.close()

    return all(checks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="验证医疗演示数据")
    parser.add_argument("--skip-embedding", action="store_true", help="跳过症状向量数量一致性校验")
    raise SystemExit(0 if verify_data(skip_embedding=parser.parse_args().skip_embedding) else 1)
