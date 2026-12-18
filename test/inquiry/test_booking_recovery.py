import pytest
from loguru import logger

from src.agents.inquiry.graph import run_inquiry_turn
from src.agents.inquiry.state import InquiryPhase
from test.inquiry.test_graph_scenarios import MemoryConsultationRepo, _reach_booking


class FailingCreateRepo(MemoryConsultationRepo):
    def __init__(self, failures):
        super().__init__()
        self.failures = failures

    async def create(self, record):
        if self.failures:
            self.failures -= 1
            return None
        return await super().create(record)


@pytest.mark.parametrize(("message", "status"), [("需要", "booked"), ("不用", "declined")])
async def test_booking_recreates_missing_consultation_before_updating(message, status):
    deps, state = await _reach_booking()
    original = deps.consultation_repo.records[state.consultation_id]["data"]
    deps.consultation_repo = FailingCreateRepo(1)
    state.consultation_id = await deps.consultation_repo.create(original)
    assert state.consultation_id is None
    result = await run_inquiry_turn(state, message, deps)
    assert result.phase is InquiryPhase.END
    assert len(deps.consultation_repo.records) == 1
    record = deps.consultation_repo.records[result.consultation_id]
    assert record["status"] == status
    assert record["data"].status == "pending_booking"
    assert record["data"].diagnosis == "感冒"


async def test_persistent_record_failure_keeps_booking_reply_and_warns():
    deps, state = await _reach_booking()
    deps.consultation_repo = FailingCreateRepo(2)
    state.consultation_id = None
    warnings = []
    sink = logger.add(lambda entry: warnings.append(entry.record), level="WARNING")
    try:
        result = await run_inquiry_turn(state, "需要", deps)
    finally:
        logger.remove(sink)
    assert "APT12345678" in result.messages[-1].content
    assert result.phase is InquiryPhase.END
    assert deps.consultation_repo.records == {}
    assert any(entry["level"].name == "WARNING" for entry in warnings)
