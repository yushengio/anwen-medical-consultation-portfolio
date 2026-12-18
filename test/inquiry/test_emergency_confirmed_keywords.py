from types import SimpleNamespace

import pytest

from src.agents.context import UserContext
from src.agents.inquiry.graph import AnswerParse, EmergencyCheck, HumanizedSymptoms
from src.agents.inquiry.messages import EMERGENCY_MESSAGE
from src.agents.inquiry.rules import EMERGENCY_KEYWORDS, find_emergency_keyword
from src.agents.inquiry.service import InquiryService
from src.agents.inquiry.session_store import InquirySessionStore
from src.agents.inquiry.state import InquiryPhase, InquiryState, PatientContext
from src.agents.inquiry.symptom_normalizer import SymptomsOutput
from test.inquiry.test_graph_scenarios import make_deps


@pytest.mark.parametrize(
    ("phase", "confirmed", "term"),
    [
        (InquiryPhase.SYMPTOM_CONFIRM, ["头痛"], "呼吸困难"),
        (InquiryPhase.SYMPTOM_CONFIRM, ["头痛"], "抽搐"),
        (InquiryPhase.SYMPTOM_CONFIRM, ["头痛"], "惊厥"),
        (InquiryPhase.SYMPTOM_CONFIRM, ["小儿发热"], "惊厥"),
        (InquiryPhase.CLARIFY, ["头痛"], "惊厥"),
        (InquiryPhase.NEW, [], "惊厥"),
    ],
)
async def test_confirmed_single_red_flag_ends_turn_and_clears_session(fake_redis, fake_llm, phase, confirmed, term):
    deps = make_deps()
    if phase is InquiryPhase.SYMPTOM_CONFIRM:
        responses, message = [AnswerParse(confirmed=[term])], "有"
    else:
        responses, message = [SymptomsOutput(symptoms=["一阵阵发紧"])], "身体又是那种感觉"
        if phase is InquiryPhase.NEW:
            responses.insert(0, EmergencyCheck(is_emergency=False))

    async def match(names):
        return [], names

    async def nearest(names, threshold):
        return {"一阵阵发紧": "惊厥"}, []

    deps.graph_repo.match_symptoms = match
    deps.symptom_index = SimpleNamespace(nearest=nearest)
    deps.llm_fast = fake_llm(responses)
    deps.session_store = InquirySessionStore(fake_redis)
    ctx = UserContext("single-keyword", "session", patient_id=2)
    await deps.session_store.save(ctx, InquiryState(
        user_id=ctx.user_id, session_id=ctx.session_id, phase=phase,
        round=0 if phase is InquiryPhase.NEW else 1,
        patient_context=PatientContext(patient_id=2),
        confirmed_symptoms=confirmed, pending_ask_symptoms=[term],
    ))

    turn = await InquiryService(deps).handle_turn(ctx, message)

    assert turn.reply == EMERGENCY_MESSAGE
    assert turn.finished and turn.phase is InquiryPhase.END
    assert turn.state.result.confirmed_symptoms == [*confirmed, term]
    assert turn.state.result.urgency_level == "emergency"
    nodes = ["parse_answer", "emergency_check"]
    if phase is InquiryPhase.NEW:
        nodes = ["load_context", "emergency_check", "extract_symptoms", "emergency_check"]
    assert turn.trace["nodes"] == nodes
    assert turn.trace["inquiry_active"] is False
    assert not await deps.session_store.is_active(ctx)
    assert await deps.session_store.load(ctx) is None
    record = next(iter(deps.consultation_repo.records.values()))
    assert record["status"] == "emergency"
    assert record["data"].inquiry_result["confirmed_symptoms"] == [*confirmed, term]
    assert deps.graph_repo.requested_top_k == []
    assert len(deps.llm_fast.inputs) == len(responses)
    deps.llm_fast.assert_exhausted()
    deps.llm_strong.assert_exhausted()


@pytest.mark.parametrize("term", ["口角肌肉的抽搐", "面肌抽搐", "痛性脸抽搐", "腹肌肌肉抽搐"])
async def test_confirmed_local_twitch_does_not_end_inquiry(fake_redis, fake_llm, term):
    deps = make_deps()
    deps.llm_fast = fake_llm([AnswerParse(confirmed=[term]), HumanizedSymptoms(symptoms=[])])
    deps.session_store = InquirySessionStore(fake_redis)
    ctx = UserContext("single-keyword", "local-twitch")
    await deps.session_store.save(ctx, InquiryState(
        user_id=ctx.user_id, session_id=ctx.session_id, phase=InquiryPhase.SYMPTOM_CONFIRM, round=1,
        confirmed_symptoms=["头痛"], pending_ask_symptoms=[term], asked_symptoms=[term],
    ))

    turn = await InquiryService(deps).handle_turn(ctx, "有")

    assert turn.phase is InquiryPhase.SYMPTOM_CONFIRM
    assert turn.trace["nodes"] == ["parse_answer", "query_candidates", "ask"]
    assert await deps.session_store.is_active(ctx)
    assert not deps.consultation_repo.records
    deps.llm_fast.assert_exhausted()


@pytest.mark.parametrize(
    ("confirmed", "term", "expected", "is_emergency"),
    [
        ([], "睡觉时突然抽搐一下", ["睡觉时突然抽搐一下"], False),
        (["腹痛"], "吐血痰", ["腹痛", "吐血痰"], False),
        (["腹痛"], "呕血", ["腹痛", "呕血"], True),
        (["头痛"], "口角肌肉的抽搐", ["头痛", "口角肌肉的抽搐"], False),
    ],
    ids=["sleep-start", "sputum-with-abdominal-pain", "hematemesis-with-abdominal-pain", "existing-local-exclusion"],
)
async def test_added_graph_exclusions_are_exact_and_keep_true_hematemesis(
    fake_redis, fake_llm, confirmed, term, expected, is_emergency,
):
    deps = make_deps()
    deps.llm_fast = fake_llm([AnswerParse(confirmed=[term]), HumanizedSymptoms(symptoms=[])])
    deps.session_store = InquirySessionStore(fake_redis)
    ctx = UserContext("exclusion-regression", term[:16])
    await deps.session_store.save(ctx, InquiryState(
        user_id=ctx.user_id, session_id=ctx.session_id, phase=InquiryPhase.SYMPTOM_CONFIRM, round=1,
        confirmed_symptoms=confirmed, pending_ask_symptoms=[term], asked_symptoms=[term],
    ))

    turn = await InquiryService(deps).handle_turn(ctx, "有")

    assert turn.state.confirmed_symptoms == expected
    assert (turn.reply == EMERGENCY_MESSAGE) is is_emergency
    if is_emergency:
        assert turn.finished and turn.phase is InquiryPhase.END
        assert turn.reply == EMERGENCY_MESSAGE
        assert turn.trace["nodes"] == ["parse_answer", "emergency_check"]
        assert not await deps.session_store.is_active(ctx)
        assert next(iter(deps.consultation_repo.records.values()))["status"] == "emergency"
    else:
        assert "急症" not in turn.trace["nodes"]
        assert not any(record["status"] == "emergency" for record in deps.consultation_repo.records.values())
        assert await deps.session_store.is_active(ctx) is not turn.finished
    assert len(deps.llm_fast.inputs) >= 1


def test_exclusions_apply_only_to_confirmed_terms_not_original_message():
    assert find_emergency_keyword("患者说吐血") == "吐血"
    assert find_emergency_keyword("患者说睡觉时突然抽搐一下") == "抽搐"
    assert find_emergency_keyword("有", ["腹痛", "吐血痰"]) is None
    assert find_emergency_keyword("有", ["腹痛", "呕血"]) == "吐血"


async def test_sputum_term_does_not_finish_abdominal_pain_followup(fake_redis, fake_llm):
    deps = make_deps()
    deps.llm_fast = fake_llm([AnswerParse(confirmed=["吐血痰"]), HumanizedSymptoms(symptoms=[])])
    deps.session_store = InquirySessionStore(fake_redis)
    ctx = UserContext("exclusion-regression", "abdomen")
    await deps.session_store.save(ctx, InquiryState(
        user_id=ctx.user_id, session_id=ctx.session_id, phase=InquiryPhase.SYMPTOM_CONFIRM,
        round=1, confirmed_symptoms=["腹痛"], pending_ask_symptoms=["吐血痰"], asked_symptoms=["吐血痰"],
    ))

    turn = await InquiryService(deps).handle_turn(ctx, "有")

    assert turn.phase is InquiryPhase.SYMPTOM_CONFIRM
    assert turn.state.confirmed_symptoms == ["腹痛", "吐血痰"]
    assert await deps.session_store.is_active(ctx)
    assert not deps.consultation_repo.records
    deps.llm_fast.assert_exhausted()


@pytest.mark.parametrize("term", ["呼吸困难", "抽搐", "惊厥"])
@pytest.mark.parametrize("answer", ["没有", "不确定"])
async def test_denied_and_unsure_red_flags_are_not_checked(fake_redis, fake_llm, term, answer):
    parsed = AnswerParse(denied=[term]) if answer == "没有" else AnswerParse(unsure=[term])
    deps = make_deps()
    deps.llm_fast = fake_llm([parsed, HumanizedSymptoms(symptoms=[])])
    deps.session_store = InquirySessionStore(fake_redis)
    ctx = UserContext("single-keyword", "negative")
    await deps.session_store.save(ctx, InquiryState(
        user_id=ctx.user_id, session_id=ctx.session_id, phase=InquiryPhase.SYMPTOM_CONFIRM, round=1,
        confirmed_symptoms=["头痛"], pending_ask_symptoms=[term], asked_symptoms=[term],
        denied_symptoms=["昏迷"], unsure_symptoms=["神志不清"],
    ))

    turn = await InquiryService(deps).handle_turn(ctx, answer)

    assert turn.phase is InquiryPhase.SYMPTOM_CONFIRM
    assert turn.state.confirmed_symptoms == ["头痛"]
    values = turn.state.denied_symptoms if answer == "没有" else turn.state.unsure_symptoms
    assert term in values
    assert turn.trace["nodes"] == ["parse_answer", "query_candidates", "ask"]
    assert await deps.session_store.is_active(ctx)
    assert not deps.consultation_repo.records
    deps.llm_fast.assert_exhausted()


@pytest.mark.parametrize(
    ("term", "keyword"),
    [("神志不清", "意识不清"), ("意识模糊", "意识不清"), ("神志模糊", "意识不清"),
     ("惊厥", "抽搐"), ("阵发性或强直性惊厥", "抽搐"), ("呕血", "吐血"),
     ("口眼歪斜", "口角歪斜"), ("口角下垂", "口角歪斜"), ("偏身麻木", "半边身子麻"),
     ("自杀行为", "想自杀"), ("心源性呼吸窘迫", "呼吸困难")],
)
def test_confirmed_graph_equivalent_returns_existing_keyword(term, keyword):
    assert find_emergency_keyword("有", [term]) == keyword


@pytest.mark.parametrize("term", ["口角肌肉的抽搐", "面肌抽搐", "痛性脸抽搐", "腹肌肌肉抽搐"])
def test_exclusion_is_exact_and_does_not_affect_message_or_hide_other_red_flags(term):
    assert find_emergency_keyword("有", ["反复高热", term]) is None
    assert find_emergency_keyword(term) == "抽搐"
    assert find_emergency_keyword("有", [term, "呼吸困难"]) == "呼吸困难"
    assert find_emergency_keyword("有", [term + "伴昏迷"]) == "昏迷"


def test_confirmed_iterable_is_not_exhausted_before_combination_check():
    assert find_emergency_keyword("有", iter(["头痛", "呕吐", "偏瘫"])) == "头痛 + 呕吐 + 一侧肢体无力"


@pytest.mark.parametrize("keyword", EMERGENCY_KEYWORDS)
def test_existing_single_keywords_are_checked_in_confirmed_symptoms(keyword):
    assert find_emergency_keyword("有", [keyword]) == keyword


def test_current_message_keeps_priority_and_graph_mapping_is_not_applied_to_raw_text():
    assert find_emergency_keyword("现在昏迷", ["呼吸困难"]) == "昏迷"
    assert find_emergency_keyword("神志模糊") is None
    assert find_emergency_keyword("有", ["神志模糊"]) == "意识不清"
