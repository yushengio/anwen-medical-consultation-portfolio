"""一键初始化本地开发数据环境。"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from collections.abc import Callable

import psycopg2
from minio import Minio
from neo4j import GraphDatabase
from pymilvus import connections
from redis import Redis
from verify_data import verify_data

from src.core.config import get_settings


def check_middleware() -> None:
    settings = get_settings()
    checks: list[tuple[str, Callable[[], None]]] = [
        (
            "PostgreSQL",
            lambda: psycopg2.connect(
                host=settings.DB_HOST,
                port=settings.DB_PORT,
                user=settings.DB_USER,
                password=settings.DB_PASSWORD,
                dbname=settings.DB_NAME,
                connect_timeout=5,
            ).close(),
        ),
        (
            "Redis",
            lambda: Redis(
                host=settings.REDIS_HOST,
                port=settings.REDIS_PORT,
                password=settings.REDIS_PASSWORD or None,
                db=settings.REDIS_DB,
                socket_timeout=5,
            ).ping(),
        ),
        (
            "Neo4j",
            lambda: _check_neo4j(settings.NEO4J_URI, settings.NEO4J_USER, settings.NEO4J_PASSWORD),
        ),
        (
            "Milvus",
            lambda: _check_milvus(settings.MILVUS_HOST, settings.MILVUS_PORT),
        ),
        (
            "MinIO",
            lambda: Minio(
                settings.MINIO_ENDPOINT,
                access_key=settings.MINIO_ACCESS_KEY,
                secret_key=settings.MINIO_SECRET_KEY,
                secure=settings.MINIO_SECURE,
            ).list_buckets(),
        ),
    ]
    failures = []
    for name, check in checks:
        try:
            check()
            print(f"通过 | {name} 可连接")
        except Exception as exc:
            failures.append((name, exc))
            print(f"失败 | {name} | {exc}")
    if failures:
        raise RuntimeError("中间件连接检查失败")


def _check_neo4j(uri: str, user: str, password: str) -> None:
    driver = GraphDatabase.driver(uri, auth=(user, password))
    try:
        driver.verify_connectivity()
    finally:
        driver.close()


def _check_milvus(host: str, port: int) -> None:
    alias = "bootstrap_health"
    connections.connect(alias=alias, host=host, port=port, timeout=5)
    connections.disconnect(alias=alias)


def run_command(name: str, command: list[str]) -> None:
    result = subprocess.run(command, check=False)
    if result.returncode:
        raise RuntimeError(f"命令退出码 {result.returncode}: {' '.join(command)}")


def run_step(name: str, action: Callable[[], None]) -> None:
    started = time.perf_counter()
    print(f"\n开始 | {name}")
    try:
        action()
    except Exception as exc:
        print(f"失败 | {name} | {exc}")
        raise
    finally:
        print(f"耗时 | {name} | {time.perf_counter() - started:.2f}s")


def main() -> int:
    parser = argparse.ArgumentParser(description="初始化天宫医疗演示环境")
    parser.add_argument("--skip-embedding", action="store_true", help="跳过症状向量化及对应校验")
    args = parser.parse_args()
    py = sys.executable

    steps: list[tuple[str, Callable[[], None]]] = [
        ("检查五个中间件", check_middleware),
        ("数据库迁移", lambda: run_command("alembic", [py, "-m", "alembic", "upgrade", "head"])),
        ("下载医学数据", lambda: run_command("download_data", [py, "scripts/download_data.py"])),
        ("导入 PostgreSQL", lambda: run_command("init_postgres", [py, "scripts/init_postgres.py"])),
        ("导入 Neo4j", lambda: run_command("init_neo4j", [py, "scripts/init_neo4j.py"])),
    ]
    if not args.skip_embedding:
        steps.append(("建立症状向量索引", lambda: run_command("init_symptom_index", [py, "scripts/init_symptom_index.py"])))
    steps.extend(
        [
            ("生成演示数据", lambda: run_command("seed_demo_data", [py, "scripts/seed_demo_data.py"])),
            ("校验数据", lambda: _verify(args.skip_embedding)),
        ]
    )

    try:
        for name, action in steps:
            run_step(name, action)
    except Exception:
        return 1
    print("\n初始化完成")
    return 0


def _verify(skip_embedding: bool) -> None:
    if not verify_data(skip_embedding=skip_embedding):
        raise RuntimeError("数据校验存在失败项")


if __name__ == "__main__":
    raise SystemExit(main())
