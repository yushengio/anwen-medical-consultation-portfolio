"""测试证据缺失、检测失败和错误引用时不输出肯定医疗结论。"""

import pytest

from src.agents.inquiry.messages import DISCLAIMER
from src.agents.knowledge.hallucination_check import check_hallucination


@pytest.mark.asyncio
@pytest.mark.parametrize("response", ["非法结构", {"is_grounded": True, "confidence": 5}])
async def test_auditor_failure_is_not_trust(fake_llm, response):
    result = await check_hallucination("问题", "证据", "断言", fake_llm([response]))
    assert result["is_grounded"] is False
    assert result["confidence"] == 0
    assert result["status"] == "verification_failed"


@pytest.mark.asyncio
async def test_no_evidence_does_not_call_model(fake_llm):
    llm = fake_llm([])
    result = await check_hallucination("问题", "", "肯定断言", llm)
    assert result["status"] == "insufficient_data"
    assert result["is_grounded"] is False
    llm.assert_exhausted()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "grounded,confidence,claims,status",
    [
        (True, 0.9, [], "grounded"),
        (False, 0.9, ["杜撰"], "unsupported"),
        (True, 0.6, [], "unsupported"),
        (True, 0.9, ["杜撰"], "unsupported"),
    ],
)
async def test_auditor_distinguishes_supported_and_unsupported(fake_llm, grounded, confidence, claims, status):
    result = await check_hallucination(
        "问题",
        "证据",
        "断言",
        fake_llm([{"is_grounded": grounded, "confidence": confidence, "unsupported_claims": claims}]),
    )
    assert result["status"] == status
    assert result["is_grounded"] == (status == "grounded")


@pytest.mark.asyncio
async def test_doc_citations_are_built_from_source_not_model(fake_llm, monkeypatch):
    import src.agents.knowledge.doc_rag as module

    async def retrieve(*a, **k):
        return [{"doc_name": "测试指南", "page_number": 2, "text": "测试事实A"}]

    monkeypatch.setattr(module, "search_docs_raw", retrieve)
    llm = fake_llm(
        [
            {"claims": [{"text": "测试事实A", "citations": [1]}]},
            {"is_grounded": True, "confidence": 1, "unsupported_claims": []},
        ]
    )
    result = await module.search_docs("问题", None, None, llm)
    assert "测试指南" in result and "2" in result and "测试事实A" in result
    assert DISCLAIMER in result
    llm.assert_exhausted()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "claim,audit",
    [
        ({"text": "凭空肯定结论", "citations": [9]}, None),
        ({"text": "凭空肯定结论", "citations": []}, None),
        (
            {"text": "凭空肯定结论", "citations": [1]},
            {"is_grounded": False, "confidence": 0, "unsupported_claims": ["缺少依据"]},
        ),
        ({"text": "凭空肯定结论", "citations": [1]}, "检测失败"),
    ],
)
async def test_unverified_claim_never_reaches_patient(fake_llm, monkeypatch, claim, audit):
    import src.agents.knowledge.doc_rag as module

    async def retrieve(*a, **k):
        return [{"doc_name": "测试指南", "text": "测试事实A"}]

    monkeypatch.setattr(module, "search_docs_raw", retrieve)
    llm = fake_llm([{"claims": [claim]}] + ([audit] if audit is not None else []))
    result = await module.search_docs("问题", None, None, llm)
    assert "凭空肯定结论" not in result
    assert any(word in result for word in ["核验失败", "无法确认", "无据"])
    assert DISCLAIMER in result
    llm.assert_exhausted()


@pytest.mark.asyncio
async def test_graph_answer_uses_same_evidence_gate(fake_llm, monkeypatch):
    import src.agents.knowledge.graph_rag as module

    async def retrieve(*a, **k):
        return [{"疾病": "测试病", "科室": "测试科"}]

    monkeypatch.setattr(module, "search_graph_raw", retrieve)
    llm = fake_llm(
        [
            {"claims": [{"text": "测试科", "citations": [1]}]},
            {"is_grounded": True, "confidence": 1, "unsupported_claims": []},
        ]
    )
    result = await module.search_graph("问题", None, llm)
    assert "测试科" in result and "图谱" in result and DISCLAIMER in result
    llm.assert_exhausted()


@pytest.mark.asyncio
async def test_empty_doc_result_is_insufficient_not_positive(fake_llm, monkeypatch):
    import src.agents.knowledge.doc_rag as module

    async def retrieve(*a, **k):
        return []

    monkeypatch.setattr(module, "search_docs_raw", retrieve)
    llm = fake_llm([])
    result = await module.search_docs("问题", None, None, llm)
    assert "数据不足" in result and DISCLAIMER in result
    llm.assert_exhausted()


@pytest.mark.asyncio
async def test_fusion_does_not_treat_sql_failure_as_evidence(fake_llm, monkeypatch):
    import src.agents.knowledge.fusion as module
    import src.agents.knowledge.nl2sql as sql

    async def failed(*a, **k):
        return "查询被安全策略拦截", ""

    monkeypatch.setattr(sql, "search_sql_raw", failed)
    llm = fake_llm([])
    result = await module.multi_channel_search("问题", llm, None, None, None, db_session=object(), channels=["nl2sql"])
    assert "核验失败" in result or "查询失败" in result
    llm.assert_exhausted()


@pytest.mark.asyncio
async def test_prescription_parse_failure_cannot_be_safe(fake_llm):
    from src.agents.knowledge.prescription_review import review_prescription

    llm = fake_llm(["非法结构"])
    result = await review_prescription("测试用途处方", llm, None, None, None)
    assert "核验失败" in result
    assert "通过" not in result and DISCLAIMER in result
    llm.assert_exhausted()


@pytest.mark.asyncio
@pytest.mark.parametrize("channel", ["doc", "graph"])
async def test_retrieval_failure_is_distinct_from_empty_result(fake_llm, monkeypatch, channel):
    async def broken(*a, **k):
        raise RuntimeError("内部错误SQL路径")

    if channel == "doc":
        import src.agents.knowledge.doc_rag as module

        monkeypatch.setattr(module, "search_docs_raw", broken)
        result = await module.search_docs("问题", None, None, fake_llm([]))
    else:
        import src.agents.knowledge.graph_rag as module

        monkeypatch.setattr(module, "search_graph_raw", broken)
        result = await module.search_graph("问题", None, fake_llm([]))
    assert "核验失败" in result and "内部错误SQL路径" not in result
    assert DISCLAIMER in result
