import pytest

from src.agents.inquiry.graph import run_inquiry_turn
from src.agents.inquiry.state import InquiryPhase
from test.inquiry.test_graph_scenarios import _reach_booking


@pytest.mark.parametrize(("message", "status", "urgency"), [
    ("不问了", "declined", "normal"),
    ("现在胸口剧痛", "emergency", "emergency"),
])
async def test_booking_interruption_updates_original_record_only(message, status, urgency):
    deps, state = await _reach_booking()
    original_id = state.consultation_id
    state = await run_inquiry_turn(state, message, deps)
    assert state.phase is InquiryPhase.END
    assert state.consultation_id == original_id
    assert len(deps.consultation_repo.records) == 1
    record = deps.consultation_repo.records[original_id]
    assert record["status"] == status
    assert record["data"].urgency_level == urgency
    if urgency == "emergency":
        assert "120" in state.messages[-1].content
        assert state.result.urgency_level == "emergency"
        assert state.result.department == "急诊科"
        assert record["data"].inquiry_result["department"] == "急诊科"
    deps.llm_fast.assert_exhausted()
    deps.llm_strong.assert_exhausted()
