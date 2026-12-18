import asyncio

import pytest

from src.agents.context import UserContext
from src.agents.knowledge import nl2sql


@pytest.mark.asyncio
async def test_chatbi_followup_uses_preceding_result_and_scopes_history(monkeypatch, fake_redis):
    from src.agents.operations import run_query

    seen = []

    async def query(question, llm, db, *, access, previous):
        seen.append((question, access.user_id, previous))
        await asyncio.sleep(0)
        return [{"week": "测试周", "total": 2}], "SELECT test"

    monkeypatch.setattr(nl2sql, "search_sql_raw", query)
    user = UserContext("7", "abc", role="operation")
    await asyncio.gather(
        run_query("上个月各科室问诊量", user, None, object(), fake_redis),
        run_query("按周拆分", user, None, object(), fake_redis),
    )
    result = await run_query("按周拆分", user, None, object(), fake_redis)
    assert seen[1][2]["question"] == "上个月各科室问诊量"
    assert result["chart"]["series"][0]["data"] == [result["table"]["rows"][0][1]]
    assert "SELECT test" not in str(result)
    await run_query("按周拆分", UserContext("8", "abc", role="operation"), None, object(), fake_redis)
    assert seen[-1][2] is None


@pytest.mark.asyncio
async def test_chatbi_denies_untrusted_role_and_uses_no_chart_for_empty(monkeypatch, fake_redis):
    from src.agents.operations import run_query

    async def query(question, llm, db, *, access, previous):
        assert access.role == "operation"
        return [], "internal"

    monkeypatch.setattr(nl2sql, "search_sql_raw", query)
    denied = await run_query("演示", UserContext("1", "test"), None, object(), fake_redis)
    empty = await run_query("演示", UserContext("1", "test", role="operation"), None, object(), fake_redis)
    assert denied["status"] == "forbidden"
    assert empty == {"status": "empty", "table": {"columns": [], "rows": []}, "chart": None}
