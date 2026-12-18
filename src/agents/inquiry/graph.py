from __future__ import annotations

import asyncio
from collections.abc import Iterable
from functools import partial
from typing import Literal

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langgraph.graph import END, StateGraph
from loguru import logger
from pydantic import BaseModel, Field

from src.agents.inquiry import prompts
from src.agents.inquiry.messages import (
    BOOKING_DECLINED,
    BOOKING_REASK,
    CLARIFY_EXHAUSTED_MESSAGE,
    EMERGENCY_MESSAGE,
    EXIT_MESSAGE,
    NO_MATCH_MESSAGE,
    confidence_level,
    render_conclusion,
    render_symptom_questions,
    resolve_department,
)
from src.agents.inquiry.ports import Appointment, ConsultationCreate
from src.agents.inquiry.rules import (
    BookingIntent,
    Candidate,
    booking_intent,
    check_convergence,
    confidence_breakdown,
    contains_exit_word,
    find_emergency_keyword,
    select_question_symptoms,
    split_long_term_memory,
    weighted_confidence,
)
from src.agents.inquiry.state import CandidateDisease, InquiryPhase, InquiryResult, InquiryState, PatientContext
from src.agents.inquiry.symptom_normalizer import SymptomsOutput


class AnswerParse(BaseModel):
    confirmed: list[str] = Field(default_factory=list)
    denied: list[str] = Field(default_factory=list)
    unsure: list[str] = Field(default_factory=list)
    new_symptoms: list[str] = Field(default_factory=list)


class BookingDecision(BaseModel):
    intent: Literal["yes", "no", "unclear"]


class EmergencyCheck(BaseModel):
    is_emergency: bool
    reason: str = ""


class HumanizedSymptoms(BaseModel):
    symptoms: list[str]


class BriefExplanation(BaseModel):
    explanation: str


SAFE_SYMPTOM_WORDING = {
    "头痛": "头疼",
    "发热": "发烧",
    "发热伴寒战": "发烧并发冷",
    "流涕": "流鼻涕",
    "咽痛": "嗓子疼",
    "咽喉干燥及灼热感": "嗓子干、发烫",
    "乏力": "没力气",
    "肌肉酸痛": "肌肉疼",
    "腹痛": "肚子疼",
    "腹泻": "拉肚子",
    "恶心": "想吐",
    "畏光": "怕光",
}


def _last_user_message(messages: Iterable[BaseMessage]) -> str:
    return next((str(message.content) for message in reversed(list(messages)) if isinstance(message, HumanMessage)), "")


def _rule_candidate(candidate: CandidateDisease) -> Candidate:
    return Candidate(
        candidate.name,
        tuple(candidate.all_symptoms),
        candidate.confidence,
        candidate.easy_get,
    )


def _weight_candidates(state: InquiryState, candidates: list[CandidateDisease]) -> list[CandidateDisease]:
    rules_candidates = [_rule_candidate(candidate) for candidate in candidates]
    context = state.patient_context
    candidates = [candidate.model_copy(deep=True) for candidate in candidates]
    for candidate in candidates:
        candidate.confidence = weighted_confidence(
            candidate.base_confidence,
            candidate.name,
            rules_candidates,
            state.denied_symptoms,
            medical_history=context.medical_history,
            long_term_memories=context.long_term_memories,
            age=context.age,
            gender=context.gender,
            easy_get=candidate.easy_get,
        )
    return sorted(candidates, key=lambda candidate: (-candidate.confidence, candidate.name))


async def _normalize_new_symptoms(
    state: InquiryState, names: list[str], deps,
) -> tuple[list[str], list[str], dict]:
    matched, unmatched = await deps.graph_repo.match_symptoms(names)
    mapped, still_unmatched, scores = {}, [], {}
    if unmatched:
        nearest_with_scores = getattr(deps.symptom_index, "nearest_with_scores", None)
        if nearest_with_scores:
            mapped, still_unmatched, scores = await nearest_with_scores(
                unmatched, deps.settings.SYMPTOM_SIMILARITY_THRESHOLD,
            )
        else:
            mapped, still_unmatched = await deps.symptom_index.nearest(
                unmatched, deps.settings.SYMPTOM_SIMILARITY_THRESHOLD,
            )
    trace = {
        "llm_extracted": names,
        "neo4j_matched": matched,
        "neo4j_unmatched": unmatched,
        "milvus_fallback": [
            {"term": term, "match": mapped.get(term), "similarity": scores.get(term)}
            for term in unmatched
        ],
        "standardized": matched + list(mapped.values()),
    }
    return matched + list(mapped.values()), still_unmatched, trace


async def _save_terminal_record(state: InquiryState, deps, *, status: str, urgency: str = "normal") -> int | None:
    return await deps.consultation_repo.create(
        ConsultationCreate(
            patient_id=state.patient_context.patient_id,
            session_id=state.session_id,
            chief_complaint="、".join(state.confirmed_symptoms[:5]) or _last_user_message(state.messages),
            diagnosis=state.result.primary_disease if state.result else None,
            department=state.result.department if state.result else None,
            urgency_level=urgency,
            status=status,
            inquiry_result=state.result.model_dump(mode="json") if state.result else None,
        )
    )


class InquiryGraphState(InquiryState):
    """仅本轮内部使用的路由字段，不写入持久化状态。"""

    unmatched_only: bool = False
    conclude_now: bool = False


def route_entry(state: InquiryGraphState) -> str:
    """仅用本地规则选择入口，使退出词和急症先于存储及模型调用。"""
    message, _ = split_long_term_memory(_last_user_message(state.messages))
    if contains_exit_word(message) or find_emergency_keyword(message, state.confirmed_symptoms):
        return "emergency_check"
    if state.phase is InquiryPhase.AWAIT_BOOKING:
        return "booking"
    if state.round == 0:
        return "load_context"
    return "parse_answer"


async def emergency_check(state: InquiryGraphState, deps) -> dict:
    logger.info("节点② 急症检查 | session={} round={}", state.session_id, state.round)
    message, _ = split_long_term_memory(_last_user_message(state.messages))
    if contains_exit_word(message):
        if state.phase is InquiryPhase.AWAIT_BOOKING and state.consultation_id is not None:
            await deps.consultation_repo.update_status(state.consultation_id, "declined")
        return {"phase": InquiryPhase.END, "messages": [AIMessage(content=EXIT_MESSAGE)]}
    emergency = bool(find_emergency_keyword(message, state.confirmed_symptoms))
    if not emergency and state.phase is InquiryPhase.NEW:
        try:
            response = await deps.llm_fast.with_structured_output(EmergencyCheck).ainvoke(
                [SystemMessage(content=prompts.emergency_prompt(message))]
            )
            emergency = response.is_emergency
        except Exception as error:
            logger.info("首轮结构化急症判断失败 | type={}", type(error).__name__)
    if not emergency:
        return {"phase": state.phase}
    result = InquiryResult(
        patient_id=state.patient_context.patient_id,
        patient_context=state.patient_context.model_dump(mode="json"),
        confirmed_symptoms=state.confirmed_symptoms,
        denied_symptoms=state.denied_symptoms,
        unmatched_symptoms=state.unmatched_symptoms,
        total_rounds=state.round,
        session_id=state.session_id,
        urgency_level="emergency",
        department="急诊科",
    )
    consultation_id = state.consultation_id
    if state.phase is InquiryPhase.AWAIT_BOOKING:
        if consultation_id is not None:
            await deps.consultation_repo.update_status(
                consultation_id, "emergency", urgency_level="emergency",
                inquiry_result=result.model_dump(mode="json"),
            )
    else:
        consultation_id = await _save_terminal_record(
            state.model_copy(update={"result": result}), deps, status="emergency", urgency="emergency"
        )
    return {"result": result, "consultation_id": consultation_id, "phase": InquiryPhase.END,
            "messages": [AIMessage(content=EMERGENCY_MESSAGE)]}


def route_after_emergency(state: InquiryGraphState) -> str:
    return END if state.phase is InquiryPhase.END else "extract_symptoms"


async def load_context(state: InquiryGraphState, deps) -> dict:
    logger.info("节点④ 加载患者上下文 | session={} round={}", state.session_id, state.round)
    try:
        async with asyncio.timeout(1):
            context = await deps.consultation_repo.load_patient_context(state.patient_context.patient_id)
        return {"patient_context": context.model_copy(update={
            "patient_id": state.patient_context.patient_id,
            "long_term_memories": list(state.patient_context.long_term_memories),
        }), "trace": {"context_loaded": True}}
    except Exception as error:
        logger.warning("问诊上下文加载失败，使用空上下文继续 | type={}", type(error).__name__)
        return {
            "patient_context": PatientContext(patient_id=state.patient_context.patient_id),
            "trace": {"context_loaded": False},
        }


async def extract_symptoms(state: InquiryGraphState, deps) -> dict:
    logger.info("节点⑤ 提取症状 | session={} round={}", state.session_id, state.round)
    message, memories = split_long_term_memory(_last_user_message(state.messages))
    try:
        response = await deps.llm_fast.with_structured_output(SymptomsOutput).ainvoke(
            [SystemMessage(content=prompts.extraction_prompt(message))]
        )
        names = [name.strip() for name in response.symptoms if name.strip()]
    except Exception:
        names = []
    normalized, unmatched, normalization = await _normalize_new_symptoms(state, names, deps)
    return {
        "confirmed_symptoms": list(dict.fromkeys([*state.confirmed_symptoms, *normalized])),
        "unmatched_symptoms": list(dict.fromkeys([*state.unmatched_symptoms, *unmatched])),
        "patient_context": state.patient_context.model_copy(update={
            "long_term_memories": [*state.patient_context.long_term_memories, *memories],
        }),
        "unmatched_only": bool(names and not normalized and unmatched),
        "trace": {"normalization": normalization},
    }


def route_after_extraction(state: InquiryGraphState) -> str:
    # 标准化后可能首次凑齐急症组合，必须先于候选查询与澄清分流。
    if find_emergency_keyword("", state.confirmed_symptoms):
        return "emergency_check"
    if state.confirmed_symptoms:
        return "query_candidates"
    return "clarify"


async def clarify(state: InquiryGraphState, deps) -> dict:
    logger.info("节点⑥ 澄清症状 | session={} round={}", state.session_id, state.round)
    if state.unmatched_only:
        result = InquiryResult(
            patient_id=state.patient_context.patient_id,
            confirmed_symptoms=state.confirmed_symptoms,
            denied_symptoms=state.denied_symptoms,
            unmatched_symptoms=state.unmatched_symptoms,
            total_rounds=state.round,
            session_id=state.session_id,
        )
        consultation_id = await _save_terminal_record(state.model_copy(update={"result": result}), deps, status="no_match")
        return {"result": result, "consultation_id": consultation_id, "candidate_diseases": [],
                "phase": InquiryPhase.END, "messages": [AIMessage(content=NO_MATCH_MESSAGE)]}
    if state.clarify_streak >= 3:
        return {"phase": InquiryPhase.END, "messages": [AIMessage(content=CLARIFY_EXHAUSTED_MESSAGE)]}
    return {"phase": InquiryPhase.CLARIFY, "clarify_streak": state.clarify_streak + 1,
            "round": state.round + 1,
            "messages": [AIMessage(content="请您再描述一下具体不舒服的部位、感觉和持续时间。")]}


async def parse_answer(state: InquiryGraphState, deps) -> dict:
    logger.info("节点⑦ 解析症状回答 | session={} round={}", state.session_id, state.round)
    message = _last_user_message(state.messages)
    if state.phase is InquiryPhase.CLARIFY:
        message, memories = split_long_term_memory(message)
        try:
            parsed = await deps.llm_fast.with_structured_output(SymptomsOutput).ainvoke(
                [SystemMessage(content=prompts.extraction_prompt(message))]
            )
            names = [name.strip() for name in parsed.symptoms if name.strip()]
        except Exception:
            names = []
        normalized, unmatched, normalization = await _normalize_new_symptoms(state, names, deps)
        return {
            "phase": InquiryPhase.NEW,
            "confirmed_symptoms": list(dict.fromkeys([*state.confirmed_symptoms, *normalized])),
            "unmatched_symptoms": list(dict.fromkeys([*state.unmatched_symptoms, *unmatched])),
            "patient_context": state.patient_context.model_copy(update={
                "long_term_memories": [*state.patient_context.long_term_memories, *memories],
            }),
            "unmatched_only": bool(names and not normalized and unmatched),
            "trace": {"normalization": normalization},
        }
    try:
        parsed = await deps.llm_fast.with_structured_output(AnswerParse).ainvoke(
            [SystemMessage(content=prompts.answer_prompt(state.pending_ask_symptoms, message))]
        )
        allowed = set(state.pending_ask_symptoms)
        confirmed = [name for name in parsed.confirmed if name in allowed]
        unsure = [name for name in parsed.unsure if name in allowed]
        denied = [name for name in parsed.denied if name in allowed]
        denied.extend(sorted(allowed - set(confirmed) - set(unsure) - set(denied)))
        new_symptoms = parsed.new_symptoms
    except Exception:
        confirmed, denied, new_symptoms = [], [], []
        unsure = list(state.pending_ask_symptoms)
    if new_symptoms:
        normalized, unmatched, normalization = await _normalize_new_symptoms(state, new_symptoms, deps)
    else:
        normalized, unmatched, normalization = [], [], {
            "llm_extracted": [], "neo4j_matched": [], "neo4j_unmatched": [], "milvus_fallback": [],
            "standardized": [],
        }
    return {
        "confirmed_symptoms": list(dict.fromkeys([*state.confirmed_symptoms, *confirmed, *normalized])),
        "denied_symptoms": list(dict.fromkeys([*state.denied_symptoms, *denied])),
        "unsure_symptoms": list(dict.fromkeys([*state.unsure_symptoms, *unsure])),
        "unmatched_symptoms": list(dict.fromkeys([*state.unmatched_symptoms, *unmatched])),
        "pending_ask_symptoms": [],
        "trace": {"normalization": normalization},
    }


def route_after_parse_answer(state: InquiryGraphState) -> str:
    # 覆盖追问确认和澄清提取两条分支，使用本轮更新后的肯定症状。
    if find_emergency_keyword("", state.confirmed_symptoms):
        return "emergency_check"
    return "query_candidates" if state.confirmed_symptoms else "clarify"


async def query_candidates(state: InquiryGraphState, deps) -> dict:
    logger.info("节点⑧ 查询候选疾病 | session={} round={}", state.session_id, state.round)
    base_candidates = await deps.graph_repo.query_candidates(state.confirmed_symptoms, top_k=5)
    base_candidates = sorted(base_candidates, key=lambda candidate: (-candidate.base_confidence, candidate.name))[:5]
    candidates = _weight_candidates(state, base_candidates)
    rules_candidates = [_rule_candidate(candidate) for candidate in base_candidates]
    scoring = []
    for candidate in candidates:
        context = state.patient_context
        scoring.append({
            "disease": candidate.name,
            **confidence_breakdown(
                candidate.base_confidence, candidate.name, rules_candidates, state.denied_symptoms,
                medical_history=context.medical_history, long_term_memories=context.long_term_memories,
                age=context.age, gender=context.gender, easy_get=candidate.easy_get,
            ),
        })
    should_conclude, force_conclude, low_discrimination = check_convergence(
        [_rule_candidate(candidate) for candidate in candidates], state.confirmed_symptoms,
        bool(state.asked_symptoms), state.round, deps.settings.INQUIRY_MAX_ROUNDS,
    )
    questions = []
    if candidates and not should_conclude:
        questions = select_question_symptoms(
            [_rule_candidate(candidate) for candidate in candidates], state.confirmed_symptoms,
            state.denied_symptoms, state.asked_symptoms, deps.settings.INQUIRY_MAX_ASK_PER_ROUND,
        )
        if not questions or state.round >= deps.settings.INQUIRY_MAX_ROUNDS:
            should_conclude, force_conclude, low_discrimination = True, True, False
    top1 = candidates[0].confidence if candidates else 0.0
    top2 = candidates[1].confidence if len(candidates) > 1 else 0.0
    if not candidates:
        trigger = "无候选疾病"
    elif state.round >= deps.settings.INQUIRY_MAX_ROUNDS or force_conclude:
        trigger = "轮数上限或无可继续追问症状"
    elif low_discrimination:
        trigger = "Top5 候选差异过小"
    elif top1 >= 0.70:
        trigger = "Top1 达到 0.70"
    elif len(candidates) > 1 and top1 - top2 + 1e-9 >= 0.30:
        trigger = "Top1 领先 Top2 至少 0.30"
    else:
        trigger = "尚未满足收敛条件"
    return {"candidate_diseases": candidates, "clarify_streak": 0, "phase": InquiryPhase.NEW,
            "unmatched_only": not candidates,
            "pending_ask_symptoms": questions, "conclude_now": should_conclude,
            "force_conclude": force_conclude, "low_discrimination": low_discrimination,
            "trace": {"candidates": scoring, "convergence": {
                "converged": should_conclude, "trigger": trigger, "top1": top1,
                "top2": top2, "margin": round(top1 - top2, 4),
            }}}


def route_after_query(state: InquiryGraphState) -> str:
    if not state.candidate_diseases:
        return "clarify"
    return "conclude" if state.conclude_now else "ask"


async def ask(state: InquiryGraphState, deps) -> dict:
    logger.info("节点⑨ 发出症状追问 | session={} round={}", state.session_id, state.round)
    questions = state.pending_ask_symptoms
    try:
        response = await deps.llm_fast.with_structured_output(HumanizedSymptoms).ainvoke(
            [SystemMessage(content=prompts.humanization_prompt(questions))]
        )
        humanized = response.symptoms if len(response.symptoms) == len(questions) else questions
        humanized = [SAFE_SYMPTOM_WORDING.get(term)
                     or (wording if term in wording or wording in term else term)
                     for term, wording in zip(questions, humanized)]
    except Exception:
        humanized = questions
    return {"phase": InquiryPhase.SYMPTOM_CONFIRM, "round": state.round + 1,
            "asked_symptoms": list(dict.fromkeys([*state.asked_symptoms, *questions])),
            "messages": [AIMessage(content=render_symptom_questions(humanized))]}


async def conclude(state: InquiryGraphState, deps) -> dict:
    logger.info("节点⑩ 生成分诊结论 | session={} round={}", state.session_id, state.round)
    candidates = _weight_candidates(state, state.candidate_diseases)
    top = candidates[0]
    suspected = [candidate.name for candidate in candidates[1:5]]
    department = resolve_department(top.department, candidates)
    explanation = ""
    try:
        response = await deps.llm_strong.with_structured_output(BriefExplanation).ainvoke(
            [SystemMessage(content=prompts.explanation_prompt(department, state.confirmed_symptoms, top.name))]
        )
        explanation = response.explanation[:150]
    except Exception as exc:
        logger.info("问诊结论简要说明生成失败，省略该段：{}", exc)
    result = InquiryResult(
        patient_id=state.patient_context.patient_id,
        patient_context=state.patient_context.model_dump(mode="json"),
        confirmed_symptoms=state.confirmed_symptoms, denied_symptoms=state.denied_symptoms,
        unmatched_symptoms=state.unmatched_symptoms, primary_disease=top.name,
        primary_confidence=top.confidence, suspected_diseases=suspected, department=department,
        recommended_checks=top.checks[:5], total_rounds=state.round, session_id=state.session_id,
        force_conclude=state.force_conclude, low_discrimination=state.low_discrimination,
    )
    consultation_id = await _save_terminal_record(state.model_copy(update={"result": result}), deps, status="pending_booking")
    reply = render_conclusion(
        result.confirmed_symptoms, result.primary_disease, confidence_level(result.primary_confidence),
        result.suspected_diseases, result.department, result.recommended_checks, explanation,
        result.unmatched_symptoms, result.force_conclude, result.low_discrimination,
    )
    return {"result": result, "consultation_id": consultation_id, "phase": InquiryPhase.AWAIT_BOOKING,
            "messages": [AIMessage(content=reply)]}


async def booking(state: InquiryGraphState, deps) -> dict:
    logger.info("节点⑫ 确认模拟挂号 | session={} round={}", state.session_id, state.round)
    message = _last_user_message(state.messages)
    intent = booking_intent(message)
    if intent is BookingIntent.UNCLEAR:
        try:
            parsed = await deps.llm_fast.with_structured_output(BookingDecision).ainvoke(
                [SystemMessage(content=prompts.booking_prompt(message))]
            )
            intent = BookingIntent(parsed.intent)
        except Exception:
            intent = BookingIntent.UNCLEAR
    consultation_id = state.consultation_id
    if (intent in (BookingIntent.YES, BookingIntent.NO) or state.booking_reask >= 1) and consultation_id is None:
        if state.result:
            consultation_id = await _save_terminal_record(state, deps, status="pending_booking", urgency=state.result.urgency_level)
        if consultation_id is None:
            logger.warning("挂号确认无法补建问诊记录 | session={}", state.session_id)
    if intent is BookingIntent.YES and state.result:
        appointment: Appointment = await deps.appointment_service.book(state.result)
        if consultation_id is not None:
            await deps.consultation_repo.update_status(consultation_id, "booked", appointment.__dict__)
        reply = (
            f"已为您成功预约挂号！\n预约号：{appointment.appointment_id}\n"
            f"就诊科室：{appointment.department}\n就诊医生：{appointment.doctor_name}\n"
            f"就诊时间：{appointment.date} {appointment.time_slot}\n"
            f"就诊序号：第 {appointment.queue_number} 号\n挂号费：{appointment.fee:g} 元\n"
            "请提前 15 分钟到诊室门口等候，祝您早日康复。（演示系统，模拟挂号）"
        )
        return {"consultation_id": consultation_id, "phase": InquiryPhase.END, "messages": [AIMessage(content=reply)]}
    if intent is BookingIntent.NO or state.booking_reask >= 1:
        if consultation_id is not None:
            await deps.consultation_repo.update_status(consultation_id, "declined")
        return {"consultation_id": consultation_id, "phase": InquiryPhase.END,
                "messages": [AIMessage(content=BOOKING_DECLINED)]}
    return {"booking_reask": state.booking_reask + 1, "messages": [AIMessage(content=BOOKING_REASK)]}


def build_inquiry_graph(deps):
    graph = StateGraph(InquiryGraphState)
    for node in (load_context, emergency_check, extract_symptoms, clarify, query_candidates,
                 ask, conclude, parse_answer, booking):
        async def run_node(state, current=node):
            update = await partial(current, deps=deps)(state)
            trace = dict(state.trace)
            trace.update(update.pop("trace", {}))
            trace["nodes"] = [*trace.get("nodes", []), current.__name__]
            update["trace"] = trace
            return update

        graph.add_node(node.__name__, run_node)
    graph.set_conditional_entry_point(route_entry, {
        "emergency_check": "emergency_check",
        "load_context": "load_context",
        "parse_answer": "parse_answer",
        "booking": "booking",
    })
    graph.add_conditional_edges("emergency_check", route_after_emergency,
                                {"extract_symptoms": "extract_symptoms", END: END})
    graph.add_edge("load_context", "emergency_check")
    graph.add_conditional_edges("parse_answer", route_after_parse_answer,
                                {name: name for name in ("query_candidates", "clarify", "emergency_check")})
    graph.add_conditional_edges("extract_symptoms", route_after_extraction,
                                {name: name for name in ("query_candidates", "clarify", "emergency_check")})
    graph.add_conditional_edges("query_candidates", route_after_query,
                                {name: name for name in ("ask", "conclude", "clarify")})
    for name in ("clarify", "booking", "ask", "conclude"):
        graph.add_edge(name, END)
    return graph.compile()


async def run_inquiry_turn(state: InquiryState, message: str, deps) -> InquiryState:
    compiled = getattr(deps, "compiled_graph", None) or build_inquiry_graph(deps)
    messages = [*state.messages, HumanMessage(content=message)]
    route_state = InquiryGraphState.model_validate({**state.model_dump(mode="python"), "messages": messages})
    entry = route_entry(route_state)
    user_message, _ = split_long_term_memory(message)
    entry_reason = (
        "exit" if contains_exit_word(user_message) else
        "emergency" if find_emergency_keyword(user_message, state.confirmed_symptoms) else
        "booking" if entry == "booking" else
        "first_turn" if entry == "load_context" else "followup"
    )
    updated = await compiled.ainvoke({
        **state.model_dump(mode="python"),
        "messages": messages,
        "trace": {"entry": entry_reason, "nodes": []},
    })
    return InquiryState.model_validate(updated)
