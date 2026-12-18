import sqlite3

import pytest
import sqlglot
from sqlglot import exp

from src.agents.knowledge.sql_policy import SQLAccess, validate_sql

ALLOWED = [
    "WITH x AS (SELECT department_id,count(*) AS total FROM consultations GROUP BY department_id) SELECT department_id,total FROM x",
    "WITH x(d,n) AS (SELECT department_id,count(*) FROM consultations GROUP BY department_id) SELECT d,n FROM x",
    "SELECT department_id,SUM(total) AS total FROM (SELECT department_id,count(*) AS total FROM consultations GROUP BY department_id) x GROUP BY department_id",
    "SELECT count(*) AS total FROM consultations UNION SELECT count(*) AS total FROM diseases",
    "SELECT count(*) AS total FROM consultations UNION ALL SELECT count(*) AS total FROM diseases",
    "SELECT count(*) FROM consultations c WHERE EXISTS(SELECT 1 FROM diseases d WHERE d.department_id=c.department_id)",
    "SELECT count(*) FROM consultations WHERE department_id IN (SELECT id FROM departments WHERE name='甲')",
    "WITH x AS (SELECT department_id FROM consultations) SELECT department_id,count(*) FROM x GROUP BY department_id",
]


@pytest.mark.parametrize("sql", ALLOWED)
def test_safe_scoped_queries_are_supported_and_every_scope_limited(sql):
    valid, compiled = validate_sql(sql)
    assert valid, compiled
    tree = sqlglot.parse_one(compiled, read="postgres")
    for query in tree.find_all(exp.Select, exp.Union):
        assert int(query.args["limit"].expression.this) <= 100


@pytest.mark.parametrize("sql", [
    "WITH x(secret) AS (SELECT phone FROM patients) SELECT count(secret) FROM x",
    "WITH x AS (SELECT patient_id AS department_id FROM consultations) SELECT count(*) FROM x",
    "SELECT count(*) FROM consultations c WHERE EXISTS(SELECT 1 FROM diseases d WHERE d.department_id=c.patient_id)",
    "SELECT count(*) FROM consultations c WHERE EXISTS(SELECT 1 FROM diseases d WHERE d.department_id=c.phone)",
    "WITH x AS (DELETE FROM consultations RETURNING department_id) SELECT count(*) FROM x",
    "WITH RECURSIVE x AS (SELECT department_id FROM consultations UNION ALL SELECT department_id FROM x) SELECT count(*) FROM x",
    "SELECT count(*) FROM consultations UNION ALL SELECT count(phone) FROM patients",
    "SELECT count(*) FROM consultations UNION ALL SELECT name FROM drugs",
    "WITH x AS (SELECT * FROM consultations) SELECT count(*) FROM x",
    "SELECT x.* FROM (SELECT count(*) FROM consultations) x",
    "SELECT count(*) FROM consultations c JOIN LATERAL (SELECT 1) x ON true",
    "SELECT count(*) FROM consultations INTERSECT SELECT count(*) FROM diseases",
    "SELECT count(*) FROM consultations WHERE department_id=:tg_department_id",
    "SELECT count(*) FROM consultations WHERE EXISTS(SELECT pg_sleep(2))",
    "SELECT count(*) OVER() FROM consultations",
    "SELECT count(*) FROM consultations c(a,b)",
    "WITH x AS (SELECT department_id FROM consultations FOR UPDATE) SELECT count(*) FROM x",
    "WITH x AS (SELECT department_id FROM consultations) SELECT count(*) FROM pg_class",
    "SELECT count(*) FROM consultations c JOIN diseases c ON true",
    "SELECT count(*) FROM consultations NATURAL JOIN diseases",
    "SELECT count(*) FROM consultations TABLESAMPLE SYSTEM(10)",
])
def test_scoped_bypasses_remain_rejected(sql):
    assert not validate_sql(sql)[0]


def test_each_nested_physical_source_is_department_scoped():
    sql = """WITH x(d,n) AS (
      SELECT c.department_id, count(*) FROM consultations c LEFT JOIN departments d
      ON d.id=c.department_id WHERE c.department_id=8 OR 1=1 GROUP BY c.department_id
    ) SELECT d,n FROM x UNION ALL
    SELECT department_id,count(*) FROM diseases WHERE department_id=8 OR 1=1 GROUP BY department_id"""
    valid, compiled = validate_sql(sql, access=SQLAccess("doc", "doctor", 7))
    assert valid
    connection = sqlite3.connect(":memory:")
    try:
        connection.executescript("""
          CREATE TABLE consultations(department_id int,urgency_level text,status text,created_at text);
          CREATE TABLE departments(id int,name text);
          CREATE TABLE diseases(id int,name text,department_id int);
          INSERT INTO consultations VALUES(7,'normal','completed',''),(8,'normal','completed','');
          INSERT INTO departments VALUES(7,'甲'),(8,'乙');
          INSERT INTO diseases VALUES(1,'甲',7),(2,'乙',8);
        """)
        # SQLite 不支持 PG 的集合分支括号，转译同一已经校验的 AST。
        statement = sqlglot.parse_one(compiled,read="postgres").sql(dialect="sqlite")
        assert connection.execute(statement,{"tg_department_id":7}).fetchall() == [(7,1),(7,1)]
    finally:
        connection.close()


@pytest.mark.integration
@pytest.mark.asyncio
async def test_scoped_queries_execute_on_isolated_postgres():
    from uuid import uuid4

    import asyncpg

    from src.core.config import get_settings

    settings = get_settings()
    name = "ext04_" + uuid4().hex
    kwargs = dict(host=settings.DB_HOST, port=settings.DB_PORT, user=settings.DB_USER, password=settings.DB_PASSWORD)
    admin = await asyncpg.connect(**kwargs, database="postgres")
    await admin.execute(f'CREATE DATABASE "{name}"')
    connection = None
    try:
        connection = await asyncpg.connect(**kwargs, database=name)
        await connection.execute("""
          CREATE TABLE consultations(department_id int,urgency_level text,status text,created_at timestamp);
          CREATE TABLE departments(id int,name text);
          CREATE TABLE diseases(id int,name text,department_id int);
          INSERT INTO consultations VALUES(7,'normal','completed',CURRENT_TIMESTAMP),(8,'normal','completed',CURRENT_TIMESTAMP);
          INSERT INTO departments VALUES(7,'甲'),(8,'乙');
          INSERT INTO diseases VALUES(1,'甲',7),(2,'乙',8);
        """)
        for sql in ALLOWED:
            for access in [SQLAccess("op", "operation"), SQLAccess("doc", "doctor", 7)]:
                valid, compiled = validate_sql(sql, access=access)
                assert valid
                parameters = []
                if ":tg_department_id" in compiled:
                    compiled = compiled.replace(":tg_department_id", "$1")
                    parameters = [7]
                rows = await connection.fetch(compiled, *parameters)
                assert rows and len(rows) <= 100
                if access.role == "doctor":
                    for row in rows:
                        assert all(value != 8 for value in row.values())
    finally:
        if connection is not None:
            await connection.close()
        await admin.execute(f'DROP DATABASE "{name}"')
        assert not await admin.fetchval("SELECT 1 FROM pg_database WHERE datname=$1", name)
        await admin.close()
