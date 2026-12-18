from types import SimpleNamespace

import pytest

from src.agents.context import UserContext
from src.agents.inquiry.graph import AnswerParse, HumanizedSymptoms
from src.agents.inquiry.messages import EMERGENCY_MESSAGE
from src.agents.inquiry.service import InquiryService
from src.agents.inquiry.session_store import InquirySessionStore
from src.agents.inquiry.state import InquiryPhase, InquiryState, PatientContext
from src.agents.inquiry.symptom_normalizer import SymptomsOutput
from test.inquiry.test_graph_scenarios import make_deps


@pytest.mark.parametrize(
    ("phase", "confirmed", "pending", "response", "message", "expected", "nodes"),
    [
        (InquiryPhase.SYMPTOM_CONFIRM, ["头痛", "呕吐"], ["偏瘫"],
         AnswerParse(confirmed=["偏瘫"]), "有", ["头痛", "呕吐", "偏瘫"],
         ["parse_answer", "emergency_check"]),
        (InquiryPhase.SYMPTOM_CONFIRM, ["胸痛"], ["呼吸困难"],
         AnswerParse(confirmed=["呼吸困难"]), "有", ["胸痛", "呼吸困难"],
         ["parse_answer", "emergency_check"]),
        (InquiryPhase.CLARIFY, ["头痛", "呕吐"], [],
         SymptomsOutput(symptoms=["单侧肌力下降"]), "左胳膊使不上劲", ["头痛", "呕吐", "偏瘫"],
         ["parse_answer", "emergency_check"]),
        (InquiryPhase.NEW, [], [],
         SymptomsOutput(symptoms=["头痛", "呕吐", "单侧肌力下降"]), "脑袋胀胀，胃里翻腾，左胳膊使不上劲",
         ["头痛", "呕吐", "偏瘫"],
         ["load_context", "emergency_check", "extract_symptoms", "emergency_check"]),
    ],
    ids=["answer_neurological", "answer_respiratory", "clarification", "first_normalization"],
)
async def test_updated_symptoms_trigger_emergency_and_clear_active_session(
    fake_redis, fake_llm, phase, confirmed, pending, response, message, expected, nodes,
):
    from src.agents.inquiry.graph import EmergencyCheck

    deps = make_deps()
    responses = [EmergencyCheck(is_emergency=False), response] if phase is InquiryPhase.NEW else [response]
    deps.llm_fast = fake_llm(responses)
    deps.session_store = InquirySessionStore(fake_redis)

    async def match_symptoms(names):
        return [name for name in names if name != "单侧肌力下降"], [name for name in names if name == "单侧肌力下降"]

    async def nearest(names, threshold):
        return {"单侧肌力下降": "偏瘫"}, []

    deps.graph_repo.match_symptoms = match_symptoms
    deps.symptom_index = SimpleNamespace(nearest=nearest)
    ctx = UserContext("emergency-test", "session", patient_id=2)
    state = InquiryState(
        user_id=ctx.user_id, session_id=ctx.session_id, phase=phase,
        round=0 if phase is InquiryPhase.NEW else 1,
        confirmed_symptoms=confirmed, pending_ask_symptoms=pending,
        patient_context=PatientContext(patient_id=2),
    )
    await deps.session_store.save(ctx, state)

    turn = await InquiryService(deps).handle_turn(ctx, message)

    assert turn.reply == EMERGENCY_MESSAGE
    assert turn.phase is InquiryPhase.END and turn.finished
    assert turn.state.result.confirmed_symptoms == expected
    assert turn.state.result.urgency_level == "emergency"
    assert turn.state.result.department == "急诊科"
    assert turn.trace["nodes"] == nodes
    assert turn.trace["inquiry_active"] is False
    assert not await deps.session_store.is_active(ctx)
    assert await deps.session_store.load(ctx) is None
    assert deps.graph_repo.requested_top_k == []
    record = next(iter(deps.consultation_repo.records.values()))
    assert record["status"] == "emergency"
    assert record["data"].inquiry_result["confirmed_symptoms"] == expected
    assert record["data"].urgency_level == "emergency"
    assert record["data"].inquiry_result["department"] == "急诊科"
    assert len(deps.consultation_repo.records) == 1
    assert len(deps.llm_fast.inputs) == len(responses)
    deps.llm_fast.assert_exhausted()
    deps.llm_strong.assert_exhausted()


async def test_confirming_general_limb_weakness_does_not_trigger_stroke_combination(fake_redis, fake_llm):
    deps = make_deps()
    deps.llm_fast = fake_llm([AnswerParse(confirmed=["四肢无力"]), HumanizedSymptoms(symptoms=[])])
    deps.session_store = InquirySessionStore(fake_redis)
    ctx = UserContext("emergency-test", "general-weakness")
    await deps.session_store.save(ctx, InquiryState(
        user_id=ctx.user_id, session_id=ctx.session_id, phase=InquiryPhase.SYMPTOM_CONFIRM, round=1,
        confirmed_symptoms=["头痛", "呕吐"], pending_ask_symptoms=["四肢无力"], asked_symptoms=["四肢无力"],
    ))

    turn = await InquiryService(deps).handle_turn(ctx, "有")

    assert turn.phase is InquiryPhase.SYMPTOM_CONFIRM
    assert turn.state.confirmed_symptoms == ["头痛", "呕吐", "四肢无力"]
    assert turn.trace["nodes"] == ["parse_answer", "query_candidates", "ask"]
    assert await deps.session_store.is_active(ctx)
    assert not deps.consultation_repo.records
    deps.llm_fast.assert_exhausted()
    deps.llm_strong.assert_exhausted()


async def test_yes_answer_with_incomplete_emergency_combination_continues(fake_redis, fake_llm):
    deps = make_deps()
    deps.llm_fast = fake_llm([AnswerParse(confirmed=["呕吐"]), HumanizedSymptoms(symptoms=[])])
    deps.session_store = InquirySessionStore(fake_redis)
    ctx = UserContext("emergency-test", "incomplete")
    await deps.session_store.save(ctx, InquiryState(
        user_id=ctx.user_id, session_id=ctx.session_id, phase=InquiryPhase.SYMPTOM_CONFIRM, round=1,
        confirmed_symptoms=["头痛"], pending_ask_symptoms=["呕吐"], asked_symptoms=["呕吐"],
    ))

    turn = await InquiryService(deps).handle_turn(ctx, "有")

    assert turn.phase is InquiryPhase.SYMPTOM_CONFIRM
    assert turn.state.confirmed_symptoms == ["头痛", "呕吐"]
    assert turn.trace["nodes"] == ["parse_answer", "query_candidates", "ask"]
    assert await deps.session_store.is_active(ctx)
    assert not deps.consultation_repo.records
    deps.llm_fast.assert_exhausted()
