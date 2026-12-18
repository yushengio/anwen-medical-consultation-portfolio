from types import SimpleNamespace

import pytest

from src.agents.inquiry.graph import (
    AnswerParse,
    BookingDecision,
    BriefExplanation,
    EmergencyCheck,
    HumanizedSymptoms,
    run_inquiry_turn,
)
from src.agents.inquiry.ports import Appointment, ConsultationCreate
from src.agents.inquiry.state import CandidateDisease, InquiryPhase, InquiryState, PatientContext
from src.agents.inquiry.symptom_normalizer import SymptomsOutput


class MemoryGraphRepo:
    def __init__(self):
        self.requested_top_k = []
        self.candidates = [
            CandidateDisease(name="感冒", base_confidence=0.4, confidence=0.4,
                             matched_symptoms=["发热", "头痛"],
                             all_symptoms=["发热", "头痛", "流涕", "咽痛", "咳嗽"],
                             department="呼吸内科", checks=["血常规"]),
            CandidateDisease(name="流行性感冒", base_confidence=0.4, confidence=0.4,
                             matched_symptoms=["发热", "头痛"],
                             all_symptoms=["发热", "头痛", "肌肉酸痛", "乏力", "咳嗽"],
                             department="呼吸内科", easy_get="儿童和老年人"),
            CandidateDisease(name="偏头痛", base_confidence=0.2, confidence=0.2,
                             matched_symptoms=["头痛"], all_symptoms=["头痛", "恶心", "畏光"],
                             department="神经内科", easy_get="女性"),
            CandidateDisease(name="急性胃肠炎", base_confidence=0.0, confidence=0.0,
                             all_symptoms=["腹痛", "腹泻", "恶心", "发热"], department="消化内科"),
        ]

    async def match_symptoms(self, names):
        known = {symptom for candidate in self.candidates for symptom in candidate.all_symptoms}
        return [name for name in names if name in known], [name for name in names if name not in known]

    async def query_candidates(self, confirmed, top_k=10):
        from src.agents.inquiry.rules import symptom_match_confidence

        self.requested_top_k.append(top_k)

        result = []
        for original in self.candidates:
            matched = [symptom for symptom in confirmed if symptom in original.all_symptoms]
            if matched:
                item = original.model_copy(deep=True)
                item.matched_symptoms = matched
                item.base_confidence = symptom_match_confidence(matched, item.all_symptoms)
                item.confidence = item.base_confidence
                result.append(item)
        return sorted(result, key=lambda item: (-item.base_confidence, item.name))[:top_k]


class MemoryConsultationRepo:
    def __init__(self):
        self.records = {}
        self.next_id = 1

    async def load_patient_context(self, patient_id):
        if patient_id == 1:
            return PatientContext(patient_id=1, age=58, gender="男", allergy_history=["青霉素"], medical_history=["高血压", "糖尿病"])
        if patient_id == 99:
            return PatientContext(patient_id=99, medical_history=["偏头痛"])
        return PatientContext(patient_id=patient_id)

    async def create(self, record: ConsultationCreate):
        record_id = self.next_id
        self.next_id += 1
        self.records[record_id] = {"data": record, "status": record.status, "appointment_info": None}
        return record_id

    async def update_status(self, consultation_id, status, appointment_info=None, inquiry_result=None, urgency_level=None):
        self.records[consultation_id]["status"] = status
        self.records[consultation_id]["appointment_info"] = appointment_info
        if inquiry_result is not None:
            self.records[consultation_id]["data"].inquiry_result = inquiry_result
        if urgency_level is not None:
            self.records[consultation_id]["data"].urgency_level = urgency_level


class MemoryAppointmentService:
    async def book(self, result):
        return Appointment("APT12345678", result.department, f"{result.department}门诊医生", "2026-11-30", "08:00-12:00", 30, 1)


def make_deps(responses=(), max_rounds=10, strong_responses=(), first_emergency=False):
    from test.fakes import FakeChatModel

    async def nearest(names, threshold):
        return {}, names

    return SimpleNamespace(
        llm_fast=FakeChatModel([EmergencyCheck(is_emergency=first_emergency), *responses]),
        llm_strong=FakeChatModel(strong_responses),
        graph_repo=MemoryGraphRepo(),
        symptom_index=SimpleNamespace(nearest=nearest),
        consultation_repo=MemoryConsultationRepo(),
        appointment_service=MemoryAppointmentService(),
        settings=SimpleNamespace(INQUIRY_MAX_ROUNDS=max_rounds, INQUIRY_MAX_ASK_PER_ROUND=3,
                                 SYMPTOM_SIMILARITY_THRESHOLD=0.85),
    )


def denial_responses():
    # 小图谱共有三轮追问；解析回答与症状口语化交替发生，不能用一长队 AnswerParse 代替。
    return [
        AnswerParse(),
        HumanizedSymptoms(symptoms=["畏光", "肌肉酸痛", "腹泻"]),
        AnswerParse(),
        HumanizedSymptoms(symptoms=["腹痛", "咳嗽", "恶心"]),
        AnswerParse(),
    ]


def new_state(patient_id=None):
    return InquiryState(phase=InquiryPhase.NEW, user_id="u-001", session_id="s-001",
                        patient_context=PatientContext(patient_id=patient_id))


async def test_t1_vague_first_message_enters_clarify_and_counts_prompt():
    deps = make_deps([SymptomsOutput(symptoms=[])])

    state = await run_inquiry_turn(new_state(), "我不太舒服", deps)

    assert state.phase is InquiryPhase.CLARIFY
    assert state.round == 1
    assert "具体" in state.messages[-1].content
    deps.llm_fast.assert_exhausted()
    deps.llm_strong.assert_exhausted()


async def test_t2_four_vague_messages_end_after_three_clarifications_without_record():
    deps = make_deps([SymptomsOutput(symptoms=[])] * 4)
    state = new_state()

    for message in ("不舒服", "还是不舒服", "说不清", "还是难受"):
        state = await run_inquiry_turn(state, message, deps)

    assert state.phase is InquiryPhase.END
    assert state.round == 3
    assert "建议您直接到医院" in state.messages[-1].content
    assert deps.consultation_repo.records == {}

    deps.llm_fast.assert_exhausted()
    deps.llm_strong.assert_exhausted()


async def test_t2b_fourth_message_with_symptoms_continues_to_questions():
    deps = make_deps([
        *[SymptomsOutput(symptoms=[])] * 3,
        SymptomsOutput(symptoms=["头痛", "发热"]),
        HumanizedSymptoms(symptoms=["乏力", "咽痛", "流涕"]),
    ])
    state = new_state()
    for message in ("不舒服", "还是不舒服", "说不清", "哦对了我头疼发烧"):
        state = await run_inquiry_turn(state, message, deps)
    assert state.phase is InquiryPhase.SYMPTOM_CONFIRM
    assert state.confirmed_symptoms == ["头痛", "发热"]
    assert state.round == 4
    deps.llm_fast.assert_exhausted()
    deps.llm_strong.assert_exhausted()


async def test_t3_headache_and_fever_asks_at_most_three_discriminating_symptoms():
    deps = make_deps([
        SymptomsOutput(symptoms=["头痛", "发热"]),
        HumanizedSymptoms(symptoms=["乏力", "咽痛", "流鼻涕"]),
    ])

    state = await run_inquiry_turn(new_state(), "头疼发烧", deps)

    assert state.phase is InquiryPhase.SYMPTOM_CONFIRM
    assert len(state.pending_ask_symptoms) <= 3
    assert state.pending_ask_symptoms == ["乏力", "咽痛", "流涕"]
    assert all(symptom not in state.pending_ask_symptoms for symptom in ("发热", "头痛"))
    deps.llm_fast.assert_exhausted()
    deps.llm_strong.assert_exhausted()


async def _reach_booking(responses=None, strong_responses=None):
    responses = responses or [
        SymptomsOutput(symptoms=["头痛", "发热"]),
        HumanizedSymptoms(symptoms=["乏力", "咽痛", "流涕"]),
        AnswerParse(confirmed=["咽痛", "流涕"]),
    ]
    if strong_responses is None:
        strong_responses = [BriefExplanation(explanation="症状与上呼吸道感染相符。")]
    deps = make_deps(responses, strong_responses=strong_responses)
    state = await run_inquiry_turn(new_state(patient_id=2), "头痛发热", deps)
    state = await run_inquiry_turn(state, "有咽痛和流涕", deps)
    return deps, state


async def test_t4_converges_with_fixed_pending_booking_conclusion_and_record():
    deps, state = await _reach_booking(strong_responses=[BriefExplanation(explanation="症状与上呼吸道感染相符。")])

    assert state.phase is InquiryPhase.AWAIT_BOOKING
    assert "感冒" in state.messages[-1].content
    assert "呼吸内科" in state.messages[-1].content
    assert "不能作为诊断依据" in state.messages[-1].content
    assert len(deps.consultation_repo.records) == 1
    record = next(iter(deps.consultation_repo.records.values()))
    assert record["status"] == "pending_booking"
    assert state.candidate_diseases[0].name == "感冒"
    assert state.candidate_diseases[0].base_confidence == pytest.approx(0.8)
    assert deps.graph_repo.requested_top_k == [5, 5]
    deps.llm_fast.assert_exhausted()
    deps.llm_strong.assert_exhausted()


async def test_t5_agreement_books_deterministically_and_updates_record():
    deps, state = await _reach_booking()

    state = await run_inquiry_turn(state, "需要", deps)

    assert state.phase is InquiryPhase.END
    assert "APT12345678" in state.messages[-1].content
    assert "模拟挂号" in state.messages[-1].content
    assert next(iter(deps.consultation_repo.records.values()))["status"] == "booked"
    deps.llm_fast.assert_exhausted()
    deps.llm_strong.assert_exhausted()


async def test_t6_decline_updates_record_without_booking():
    deps, state = await _reach_booking()

    state = await run_inquiry_turn(state, "不用了", deps)

    assert state.phase is InquiryPhase.END
    assert "您可以随时回来预约" in state.messages[-1].content
    assert next(iter(deps.consultation_repo.records.values()))["status"] == "declined"
    deps.llm_fast.assert_exhausted()
    deps.llm_strong.assert_exhausted()


async def test_t7_unclear_booking_is_reasked_once_then_declined():
    deps, state = await _reach_booking(responses=[
        SymptomsOutput(symptoms=["头痛", "发热"]),
        HumanizedSymptoms(symptoms=["乏力", "咽痛", "流涕"]),
        AnswerParse(confirmed=["咽痛", "流涕"]),
        BookingDecision(intent="unclear"),
        BookingDecision(intent="unclear"),
    ])

    state = await run_inquiry_turn(state, "嗯我想想", deps)
    assert state.phase is InquiryPhase.AWAIT_BOOKING
    assert state.booking_reask == 1
    assert "需要我帮您预约吗" in state.messages[-1].content
    state = await run_inquiry_turn(state, "我还没想好", deps)
    assert state.phase is InquiryPhase.END
    assert next(iter(deps.consultation_repo.records.values()))["status"] == "declined"
    deps.llm_fast.assert_exhausted()
    deps.llm_strong.assert_exhausted()


async def test_t8_initial_emergency_saves_emergency_record_without_llm():
    deps = make_deps([])

    state = await run_inquiry_turn(new_state(), "胸口剧痛喘不上气", deps)

    assert state.phase is InquiryPhase.END
    assert state.result.department == "急诊科"
    assert "120" in state.messages[-1].content
    record = next(iter(deps.consultation_repo.records.values()))
    assert record["status"] == "emergency"
    assert record["data"].urgency_level == "emergency"
    assert deps.llm_fast.inputs == []
    # 规则急症必须零模型调用；保留预置的首轮急症响应作为禁止模型调用的哨兵。
    deps.llm_strong.assert_exhausted()


async def test_first_turn_structured_emergency_check_can_escalate_without_keyword():
    deps = make_deps(first_emergency=True)

    state = await run_inquiry_turn(new_state(), "我突然意识模糊", deps)

    assert state.phase is InquiryPhase.END
    assert state.result.department == "急诊科"
    assert "120" in state.messages[-1].content
    assert next(iter(deps.consultation_repo.records.values()))["status"] == "emergency"
    deps.llm_fast.assert_exhausted()
    deps.llm_strong.assert_exhausted()


async def test_t9_emergency_keyword_is_checked_on_later_turns():
    deps = make_deps([
        SymptomsOutput(symptoms=["头痛", "发热"]),
        HumanizedSymptoms(symptoms=["乏力", "咽痛", "流涕"]),
        AnswerParse(),
        HumanizedSymptoms(symptoms=["咳嗽", "肌肉酸痛", "恶心"]),
    ])
    state = await run_inquiry_turn(new_state(), "头痛发热", deps)
    state = await run_inquiry_turn(state, "都没有", deps)
    state = await run_inquiry_turn(state, "现在胸口剧痛", deps)

    assert state.phase is InquiryPhase.END
    assert state.result.department == "急诊科"
    assert "120" in state.messages[-1].content
    assert next(reversed(deps.consultation_repo.records.values()))["status"] == "emergency"
    deps.llm_fast.assert_exhausted()
    deps.llm_strong.assert_exhausted()


async def test_t9b_emergency_combination_uses_confirmed_symptoms_across_turns():
    deps = make_deps([])
    state = InquiryState(
        phase=InquiryPhase.SYMPTOM_CONFIRM,
        user_id="u-001",
        session_id="s-001",
        confirmed_symptoms=["头痛", "呕吐"],
    )

    state = await run_inquiry_turn(state, "现在一侧肢体无力", deps)

    assert state.phase is InquiryPhase.END
    assert state.result.department == "急诊科"
    assert "120" in state.messages[-1].content
    assert next(iter(deps.consultation_repo.records.values()))["status"] == "emergency"
    assert deps.llm_fast.inputs == []
    deps.llm_strong.assert_exhausted()


async def test_t10_exit_clears_phase_without_writing_record():
    deps = make_deps([
        SymptomsOutput(symptoms=["头痛", "发热"]),
        HumanizedSymptoms(symptoms=["乏力", "咽痛", "流涕"]),
    ])
    state = await run_inquiry_turn(new_state(), "头痛发热", deps)

    state = await run_inquiry_turn(state, "不问了", deps)

    assert state.phase is InquiryPhase.END
    assert "已结束本次问诊" in state.messages[-1].content
    assert deps.consultation_repo.records == {}
    deps.llm_fast.assert_exhausted()
    deps.llm_strong.assert_exhausted()


async def test_t11_denials_force_conclusion_when_no_more_questions_remain():
    responses = [SymptomsOutput(symptoms=["头痛", "发热"]), HumanizedSymptoms(symptoms=["乏力", "咽痛", "流涕"])]
    responses.extend(denial_responses())
    deps = make_deps(responses, strong_responses=[BriefExplanation(explanation="")])
    state = await run_inquiry_turn(new_state(), "头痛发热", deps)
    seen = []
    for _ in range(12):
        seen.extend(state.pending_ask_symptoms)
        if state.phase is not InquiryPhase.SYMPTOM_CONFIRM:
            break
        state = await run_inquiry_turn(state, "都没有", deps)
    assert state.phase is InquiryPhase.AWAIT_BOOKING
    assert state.round <= 10
    assert "信息有限" in state.messages[-1].content
    assert len(seen) == len(set(seen))
    deps.llm_fast.assert_exhausted()
    deps.llm_strong.assert_exhausted()


async def test_t11b_max_rounds_force_conclusion_on_next_turn():
    deps = make_deps(
        [SymptomsOutput(symptoms=["头痛", "发热"]), HumanizedSymptoms(symptoms=["乏力", "咽痛", "流涕"]), AnswerParse()],
        max_rounds=2,
        strong_responses=[BriefExplanation(explanation="")],
    )
    state = await run_inquiry_turn(new_state(), "头痛发热", deps)
    state = await run_inquiry_turn(state, "都没有", deps)
    state = await run_inquiry_turn(state, "还是都没有", deps)

    assert state.phase is InquiryPhase.AWAIT_BOOKING
    assert state.round <= 2
    assert "信息有限" in state.messages[-1].content
    deps.llm_fast.assert_exhausted()
    deps.llm_strong.assert_exhausted()


async def test_t12_unmatched_symptom_ends_with_no_match_record():
    deps = make_deps([SymptomsOutput(symptoms=["未知症状"])])

    state = await run_inquiry_turn(new_state(), "有个很奇怪的症状", deps)

    assert state.phase is InquiryPhase.END
    assert "无法在知识库中找到匹配" in state.messages[-1].content
    assert next(iter(deps.consultation_repo.records.values()))["status"] == "no_match"
    deps.llm_fast.assert_exhausted()
    deps.llm_strong.assert_exhausted()


async def test_t13_extra_symptom_from_answer_is_added_to_confirmed():
    deps, state = await _reach_booking(responses=[
        SymptomsOutput(symptoms=["头痛", "发热"]),
        HumanizedSymptoms(symptoms=["乏力", "咽痛", "流涕"]),
        AnswerParse(confirmed=["咽痛"], new_symptoms=["腹泻"]),
        HumanizedSymptoms(symptoms=["畏光", "肌肉酸痛", "腹痛"]),
    ], strong_responses=[])

    assert "腹泻" in state.confirmed_symptoms
    deps.llm_fast.assert_exhausted()
    deps.llm_strong.assert_exhausted()


async def test_t14_parse_error_does_not_interrupt_and_marks_pending_unsure():
    deps = make_deps([
        SymptomsOutput(symptoms=["头痛", "发热"]),
        HumanizedSymptoms(symptoms=["乏力", "咽痛", "流涕"]),
    ], strong_responses=[])
    state = await run_inquiry_turn(new_state(), "头痛发热", deps)
    pending = list(state.pending_ask_symptoms)

    state = await run_inquiry_turn(state, "我不确定", deps)

    assert state.phase is InquiryPhase.SYMPTOM_CONFIRM
    assert set(state.unsure_symptoms) == set(pending)
    assert not set(state.pending_ask_symptoms) & set(pending)
    deps.llm_fast.assert_exhausted()
    deps.llm_strong.assert_exhausted()


async def test_t15_medical_history_adds_point_fifteen_to_disease_confidence():
    deps = make_deps([
        SymptomsOutput(symptoms=["头痛", "恶心"]),
        HumanizedSymptoms(symptoms=["畏光", "发热", "咳嗽"]),
    ])
    state = new_state(patient_id=99)

    state = await run_inquiry_turn(state, "头痛恶心", deps)

    migraine = next(item for item in state.candidate_diseases if item.name == "偏头痛")
    assert migraine.confidence == pytest.approx(migraine.base_confidence + 0.15, abs=0.0001)
    deps.llm_fast.assert_exhausted()
    deps.llm_strong.assert_exhausted()


async def test_t16_long_term_memory_is_separated_before_symptom_extraction():
    deps = make_deps([
        SymptomsOutput(symptoms=["头痛", "恶心"]),
        HumanizedSymptoms(symptoms=["畏光", "发热", "咳嗽"]),
    ])

    state = await run_inquiry_turn(new_state(), "头痛恶心 [长期记忆] 有偏头痛病史", deps)

    assert state.patient_context.long_term_memories == ["有偏头痛病史"]
    prompt = deps.llm_fast.inputs[0]
    assert "长期记忆" not in str(prompt)
    migraine = next(item for item in state.candidate_diseases if item.name == "偏头痛")
    assert migraine.confidence >= migraine.base_confidence + 0.1
    deps.llm_fast.assert_exhausted()
    deps.llm_strong.assert_exhausted()


async def test_t17_explanation_failure_keeps_fixed_conclusion():
    deps, state = await _reach_booking(strong_responses=[])

    assert state.phase is InquiryPhase.AWAIT_BOOKING
    assert "感冒" in state.messages[-1].content
    assert "不能作为诊断依据" in state.messages[-1].content
    assert "简要说明" not in state.messages[-1].content
    deps.llm_fast.assert_exhausted()
    deps.llm_strong.assert_exhausted()


async def test_t18_same_symptom_is_never_asked_twice():
    responses = [SymptomsOutput(symptoms=["头痛", "发热"]), HumanizedSymptoms(symptoms=["a", "b", "c"])]
    responses.extend(denial_responses())
    deps = make_deps(responses, strong_responses=[BriefExplanation(explanation="")])
    state = await run_inquiry_turn(new_state(), "头痛发热", deps)
    asked = list(state.asked_symptoms)
    for _ in range(10):
        if state.phase is not InquiryPhase.SYMPTOM_CONFIRM:
            break
        state = await run_inquiry_turn(state, "都没有", deps)
        asked.extend(symptom for symptom in state.asked_symptoms if symptom not in asked)
    assert len(asked) == len(set(asked))
    deps.llm_fast.assert_exhausted()
    deps.llm_strong.assert_exhausted()
