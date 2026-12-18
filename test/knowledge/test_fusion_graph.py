import pytest

from src.agents.context import UserContext
from src.agents.knowledge import fusion, nl2sql
from src.agents.knowledge.tools import KnowledgeDeps, build_knowledge_tools


@pytest.mark.asyncio
async def test_fusion_tool_passes_all_selected_channels_and_tracks_outcomes(monkeypatch, fake_llm):
    context = UserContext("10", "session", role="doctor", department_id=7)
    database = object()

    async def docs(*args, access, **kwargs):
        assert access is context
        return []

    async def graph(*args):
        raise RuntimeError("internal graph error")

    async def sql(question, llm, db, *, access):
        assert db is database and access.department_id == 7
        return [{"total": 42}], "internal SQL"

    monkeypatch.setattr(fusion, "search_docs_raw", docs)
    monkeypatch.setattr(fusion, "search_graph_raw", graph)
    monkeypatch.setattr(nl2sql, "search_sql_raw", sql)
    deps = KnowledgeDeps(fake_llm([]), None, None, None, db_session=database, context=context)
    tool = next(tool for tool in build_knowledge_tools(deps) if tool.name == "search_knowledge_multi")
    reply = await tool.ainvoke({"question": "演示", "channels": ["doc_rag", "graph_rag", "nl2sql"]})
    assert "42" in reply and "文档：无结果" in reply and "图谱：失败" in reply and "统计：成功" in reply
    assert "internal" not in reply


@pytest.mark.asyncio
async def test_fusion_denies_sql_to_patient_before_dispatch(monkeypatch, fake_llm):
    async def sql(*args, **kwargs):
        pytest.fail("越权查询不能进入 SQL 执行层")

    monkeypatch.setattr(nl2sql, "search_sql_raw", sql)
    reply = await fusion.multi_channel_search(
        "演示",
        fake_llm([]),
        None,
        None,
        None,
        db_session=object(),
        channels=["nl2sql"],
        access=UserContext("1", "s"),
    )
    assert "核验失败" in reply and "无权" in reply


@pytest.mark.asyncio
async def test_multi_channel_trace_contains_sources_queries_and_audit(monkeypatch, fake_llm):
    access = UserContext("10", "session", role="doctor", department_id=7)
    trace = {}

    async def docs(*_args, **_kwargs):
        return [{"doc_name": "合成指南", "page_number": 2, "text": "可核对事实", "score": 0.9}]

    async def graph(*_args):
        return [{"疾病": "合成病", "症状": "合成症状"}], "MATCH (d:Disease) RETURN d.name AS name LIMIT 50"

    async def sql(*_args, **_kwargs):
        return [{"total": 2}], "SELECT count(*) AS total FROM consultations LIMIT 100"

    monkeypatch.setattr(fusion, "search_docs_raw", docs)
    monkeypatch.setattr(fusion, "search_graph_raw_with_trace", graph)
    monkeypatch.setattr(nl2sql, "search_sql_raw", sql)
    llm = fake_llm([
        {"claims": [{"text": "可核对事实", "citations": [1]}]},
        {"is_grounded": True, "confidence": 0.95, "unsupported_claims": []},
    ])

    await fusion.multi_channel_search(
        "合成问题", llm, None, None, None, db_session=object(),
        channels=["doc_rag", "graph_rag", "nl2sql"], access=access, trace=trace,
    )

    assert trace["document_chunks"][0]["doc_name"] == "合成指南"
    assert trace["graph_paths"][0]["疾病"] == "合成病"
    assert trace["cypher"].endswith("LIMIT 50")
    assert "SELECT count" in trace["sql"]
    assert trace["hallucination_audit"]["status"] == "grounded"
    assert set(trace["channels"].values()) == {"成功"}
