from src.agents.context import UserContext
from src.core import demo_trace


def test_trace_is_only_enabled_for_doctor_and_operation(monkeypatch):
    from src.core.config import Settings

    monkeypatch.setattr(demo_trace, "get_settings", lambda: Settings(DEMO_TRACE_ENABLED=True))

    assert demo_trace.trace_allowed("doctor")
    assert demo_trace.trace_allowed("operation")
    assert not demo_trace.trace_allowed("patient")
    assert not demo_trace.trace_allowed("pharmacist")


def test_trace_redacts_identifiers_secrets_and_sensitive_fields():
    trace = demo_trace.safe_trace({
        "phone": "13812345678",
        "id_card": "11010519491231002X",
        "sql": "SELECT 13812345678 AS phone_number",
        "cypher": "MATCH (d:Disease) RETURN $value sk-test-key-12345",
        "nested": {"api_key": "sk-test-key-12345", "nodes": ["extract_symptoms"]},
    })

    rendered = str(trace)
    assert "13812345678" not in rendered
    assert "11010519491231002X" not in rendered
    assert "sk-test-key-12345" not in rendered
    assert "phone" not in trace and "id_card" not in trace
    assert "api_key" not in trace["nested"]


def test_trace_drops_sensitive_aliases_and_formatted_phone_numbers():
    trace = demo_trace.safe_trace({
        "patient_phone": "+86 138-1234-5678",
        "idCardNo": "11010519491231002X",
        "secret_key": "service-secret-value",
        "apiKey": "arbitrary-api-key-value",
        "stage": "联系患者 138 1234 5678",
    })

    assert trace == {"stage": "联系患者 [已脱敏]"}


async def test_chatbi_trace_contains_generated_sql_table_and_chart(fake_redis, monkeypatch):
    import src.agents.operations as operations

    async def sql(*_args, **_kwargs):
        return [{"科室": "合成科室", "数量": 3}], "SELECT name, count(*) FROM consultations GROUP BY name LIMIT 100"

    monkeypatch.setattr(operations.nl2sql, "search_sql_raw", sql)
    result = await operations.run_query(
        "合成统计", UserContext(user_id="1", session_id="chatbi", role="operation"),
        object(), object(), fake_redis, trace_enabled=True,
    )

    assert result["trace"]["entry"] == "chatbi"
    assert "SELECT name" in result["trace"]["sql"]
    assert result["trace"]["table"] == result["table"]
    assert result["trace"]["chart"] == result["chart"]
