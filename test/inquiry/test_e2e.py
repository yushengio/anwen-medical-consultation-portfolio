import uuid

import pytest
from sqlalchemy import select

from src.agents.context import UserContext
from src.agents.inquiry.service import get_inquiry_service
from src.agents.inquiry.state import InquiryPhase
from src.infra.database import AsyncSessionLocal, engine
from src.modules.medical.model import Consultation


@pytest.mark.integration
async def test_real_inquiry_books_for_demo_patient_two():
    service = get_inquiry_service()
    session_id = f"e2e-{uuid.uuid4().hex[:12]}"
    context = UserContext(user_id="demo-user", session_id=session_id, patient_id=2)
    dialogue = []
    try:
        result = await service.handle_turn(
            context,
            "这两天头疼，还有点发烧，流鼻涕",
            start=True,
        )
        dialogue.append(("这两天头疼，还有点发烧，流鼻涕", result.reply))
        turns = 1
        while result.phase is not InquiryPhase.AWAIT_BOOKING and not result.finished and turns <= 10:
            result = await service.handle_turn(context, "有的")
            dialogue.append(("有的", result.reply))
            turns += 1

        assert result.round <= 10
        assert turns <= 11
        assert result.phase is InquiryPhase.AWAIT_BOOKING
        result = await service.handle_turn(context, "需要")
        dialogue.append(("需要", result.reply))
        assert result.finished
        assert result.phase is InquiryPhase.END

        async with AsyncSessionLocal() as session:
            record = await session.scalar(
                select(Consultation).where(Consultation.session_id == session_id)
            )
            assert record is not None
            assert record.status == "booked"
            assert record.inquiry_result["department"]

        print("\n真实问诊对话：")
        for user_text, assistant_text in dialogue:
            print(f"患者：{user_text}\n系统：{assistant_text}\n")
    finally:
        await service.store.clear(context)
        async with AsyncSessionLocal() as session:
            record = await session.scalar(
                select(Consultation).where(Consultation.session_id == session_id)
            )
            if record is not None:
                await session.delete(record)
                await session.commit()
        await engine.dispose()
