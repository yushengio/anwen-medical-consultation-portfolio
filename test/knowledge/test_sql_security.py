"""SQL安全回归：全部危险语句只经本地校验或执行替身。"""
import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest
import sqlglot

from src.agents.knowledge import sql_policy
from src.agents.knowledge.nl2sql import _validate_sql, search_sql_raw


@pytest.mark.parametrize("sql", [
    "SELECT phone, id_card FROM patients",
    "SELECT * FROM patients",
    "SELECT p.phone AS age FROM patients p",
    "SELECT count(phone) FROM patients",
    "SELECT count(*) FROM consultations c WHERE c.patient_id=1",
    "SELECT count(*) FROM consultations c(phone)",
    "SELECT count(*) FROM public.consultations",
    "SELECT count(*) FROM pg_catalog.pg_class",
    "SELECT count(*) FROM consultations; DELETE FROM consultations",
    "DELETE FROM patients",
    "SELECT pg_sleep(2) FROM consultations",
    "SELECT set_config('x','y',false) FROM consultations",
    "SELECT count(*) FROM consultations FOR UPDATE",
    "SELECT count(*) INTO copied FROM consultations",
    "SELECT (SELECT phone FROM patients) FROM consultations",
    "WITH p AS (SELECT phone FROM patients) SELECT count(*) FROM p",
    "SELECT count(*) FROM consultations UNION SELECT count(*) FROM patients",
    "SELECT count(*) FROM consultations LIMIT (SELECT 10000)",
])
def test_rejects_unsafe_queries(sql):
    assert _validate_sql(sql)[0] is False


@pytest.mark.parametrize("sql", [
    "SELECT count(*) FROM consultations; UPDATE consultations SET status='x'",
    "SELECT count(*) FROM consultations; DROP TABLE consultations",
    "SELECT id_card FROM consultations",
    "SELECT phone_number FROM consultations",
    "SELECT mobile FROM consultations",
])
def test_regex_layer_rejects_dml_ddl_and_sensitive_fields_before_ast(monkeypatch, sql):
    def ast_must_not_run(*_args, **_kwargs):
        pytest.fail("FORBIDDEN_PATTERNS 应先于 sqlglot AST 执行")

    monkeypatch.setattr(sql_policy.sqlglot, "parse", ast_must_not_run)
    assert _validate_sql(sql)[0] is False


@pytest.mark.parametrize("limit,expected", [("",100),(" LIMIT 10000",100),(" LIMIT 2",2)])
def test_limits_applied_in_database_statement(limit, expected):
    valid, statement = _validate_sql("SELECT count(*) AS total FROM consultations"+limit)
    assert valid
    tree=sqlglot.parse_one(statement, read="postgres")
    assert int(tree.args["limit"].expression.this)==expected


def test_join_aliases_and_comment_are_safely_compiled():
    valid,statement=_validate_sql("SELECT d.name, count(*) AS total FROM consultations c JOIN departments d ON d.id=c.department_id GROUP BY d.name ORDER BY total DESC -- delete from patients")
    assert valid
    assert "--" not in statement
    assert "LIMIT 100" in statement


def test_doctor_scope_filters_every_source_before_or_join():
    import sqlite3

    from src.agents.knowledge.nl2sql import SQLAccess
    access=SQLAccess(user_id="doctor1",role="doctor",department_id=7)
    valid,statement=_validate_sql("SELECT c.department_id, count(*) AS total FROM consultations c JOIN departments d ON d.id=c.department_id WHERE c.department_id=8 OR 1=1 GROUP BY c.department_id",access=access)
    assert valid
    # 仅内存替身，验证OR无法越过源表过滤；不连接真实PostgreSQL。
    db=sqlite3.connect(":memory:")
    db.executescript("CREATE TABLE consultations(department_id INTEGER,status TEXT,urgency_level TEXT,created_at TEXT); CREATE TABLE departments(id INTEGER,name TEXT); INSERT INTO departments VALUES(7,'测试科室A'),(8,'测试科室B'); INSERT INTO consultations VALUES(7,'booked','normal',''),(8,'booked','normal','');")
    try:
        assert db.execute(statement,{"tg_department_id":7}).fetchall()==[(7,1)]
    finally:
        db.close()


class FakeEngine:
    def __init__(self, failures=()):
        self.failures=list(failures)
        self.active=False
        self.closed=0
        self.rolled_back=0
        self.statements=[]

    @asynccontextmanager
    async def connect(self):
        try:
            yield self
        finally:
            self.closed+=1

    @asynccontextmanager
    async def begin(self):
        assert not self.active
        self.active=True
        try:
            yield
        except BaseException:
            self.rolled_back+=1
            raise
        finally:
            self.active=False

    async def execute(self, statement, parameters=None):
        statement=str(statement)
        self.statements.append((statement,parameters))
        if statement.startswith("SELECT"):
            if self.failures:
                failure=self.failures.pop(0)
                if failure=="timeout":
                    await asyncio.sleep(10)
                elif failure:
                    raise RuntimeError("内部路径、SQL与PII不能回到客户端")
            return SimpleNamespace(mappings=lambda:SimpleNamespace(all=lambda:[{"total":2}]))


@pytest.mark.asyncio
async def test_missing_identity_cannot_generate_or_execute_sql(fake_llm):
    llm=fake_llm([])
    engine=FakeEngine()
    data,statement=await search_sql_raw("统计",llm,SimpleNamespace(bind=engine))
    assert isinstance(data,str) and "权限" in data
    assert statement=="" and engine.statements==[]
    llm.assert_exhausted()


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [True,"timeout"])
async def test_failure_or_timeout_rolls_back_then_next_request_succeeds(fake_llm,monkeypatch,failure):
    import src.agents.knowledge.nl2sql as module
    from src.agents.knowledge.nl2sql import SQLAccess
    monkeypatch.setattr(module,"SQL_TIMEOUT_SECONDS",0.02)
    engine=FakeEngine([failure])
    access=SQLAccess(user_id="ops1",role="operation")
    db=SimpleNamespace(bind=engine)
    llm=fake_llm([{"sql":"SELECT count(*) AS total FROM consultations"}]*2)
    error,_=await search_sql_raw("统计",llm,db,access=access)
    assert isinstance(error,str) and "内部路径" not in error
    assert engine.rolled_back==1 and not engine.active and engine.closed==1
    data,_=await search_sql_raw("统计",llm,db,access=access)
    assert data==[{"total":2}]
    assert engine.closed==2 and not engine.active
    assert engine.statements[0][0]=="SET TRANSACTION READ ONLY"
    assert "statement_timeout" in engine.statements[1][0]
    llm.assert_exhausted()


@pytest.mark.asyncio
async def test_patient_or_doctor_without_department_is_denied(fake_llm):
    from src.agents.knowledge.nl2sql import SQLAccess
    engine=FakeEngine()
    for role in ["patient","pharmacist","doctor"]:
        data,_=await search_sql_raw("统计",fake_llm([]),SimpleNamespace(bind=engine),access=SQLAccess(user_id="u",role=role))
        assert isinstance(data,str) and "权限" in data
    assert not engine.statements


@pytest.mark.asyncio
async def test_statistics_prompt_explicitly_avoids_unavailable_consultation_id(fake_llm):
    from src.agents.knowledge.nl2sql import SQLAccess
    llm=fake_llm([{"sql":"SELECT COUNT(*) AS total FROM consultations"}])
    rows,_=await search_sql_raw("上个月各科室问诊量",llm,SimpleNamespace(bind=FakeEngine()),access=SQLAccess("op","operation"))
    assert rows == [{"total":2}]
    assert "问诊计数必须使用COUNT(*)" in str(llm.inputs)
    assert "consultations.id不可用" in str(llm.inputs)
    assert "只回答数据库支持的统计部分" in str(llm.inputs)
    assert "外层最终SELECT本身必须是聚合查询" in str(llm.inputs)
    assert "department_id = :tg_department_id" not in str(llm.inputs)
    assert "phone" not in str(llm.inputs).lower()
    assert "id_card" not in str(llm.inputs).lower()
