from langchain_core.messages import HumanMessage

from src.agents.inquiry import graph as graph_module
from src.agents.inquiry.graph import build_inquiry_graph
from test.inquiry.test_graph_scenarios import (
    AnswerParse,
    BriefExplanation,
    HumanizedSymptoms,
    SymptomsOutput,
    make_deps,
    new_state,
)


async def steps(compiled, state, message):
    return [update async for update in compiled.astream(
        {**state.model_dump(mode="python"), "messages": [*state.messages, HumanMessage(content=message)]},
        stream_mode="updates",
    )]


async def test_graph_executes_separate_nodes_for_questions_and_partial_updates():
    deps = make_deps([
        SymptomsOutput(symptoms=["头痛", "发热"]),
        HumanizedSymptoms(symptoms=["乏力", "咽痛", "流涕"]),
    ])
    state = new_state()
    before = state.model_dump()
    updates = await steps(build_inquiry_graph(deps), state, "头疼发烧")
    assert [next(iter(item)) for item in updates] == [
        "load_context", "emergency_check", "extract_symptoms", "query_candidates", "ask",
    ]
    assert state.model_dump() == before
    for update in updates:
        delta = next(iter(update.values()))
        assert "user_id" not in delta and "session_id" not in delta
        if "messages" in delta:
            assert len(delta["messages"]) == 1
    deps.llm_fast.assert_exhausted()


async def test_graph_contains_exactly_the_nine_required_nodes():
    deps = make_deps()

    nodes = set(build_inquiry_graph(deps).get_graph().nodes)

    assert nodes - {"__start__", "__end__"} == {
        "load_context", "emergency_check", "extract_symptoms", "clarify", "query_candidates",
        "ask", "conclude", "parse_answer", "booking",
    }


async def test_emergency_and_exit_short_circuit_graph_nodes():
    deps = make_deps()
    compiled = build_inquiry_graph(deps)
    emergency = await steps(compiled, new_state(), "胸口剧痛")
    assert [next(iter(item)) for item in emergency] == ["emergency_check"]
    exit_updates = await steps(compiled, new_state(), "不问了")
    assert [next(iter(item)) for item in exit_updates] == ["emergency_check"]
    assert deps.llm_fast.inputs == []


async def test_answer_routes_to_conclusion_and_cached_graph_is_reused(monkeypatch):
    deps = make_deps([
        SymptomsOutput(symptoms=["头痛", "发热"]),
        HumanizedSymptoms(symptoms=["乏力", "咽痛", "流涕"]),
        AnswerParse(confirmed=["咽痛", "流涕"]),
    ], strong_responses=[BriefExplanation(explanation="")])
    deps.compiled_graph = build_inquiry_graph(deps)
    state = await graph_module.run_inquiry_turn(new_state(), "头疼发烧", deps)
    monkeypatch.setattr(graph_module, "build_inquiry_graph", lambda *args: (_ for _ in ()).throw(AssertionError("不能重新编译")))
    updates = await steps(deps.compiled_graph, state, "咽痛流涕都有")
    assert [next(iter(item)) for item in updates] == [
        "parse_answer", "query_candidates", "conclude",
    ]
    final = await graph_module.run_inquiry_turn(
        state.model_copy(update={"phase": graph_module.InquiryPhase.AWAIT_BOOKING,
                                 "consultation_id": 1}), "不用", deps
    )
    assert final.phase is graph_module.InquiryPhase.END
    deps.llm_fast.assert_exhausted()
    deps.llm_strong.assert_exhausted()


async def test_clarification_answer_returns_through_parse_answer():
    deps = make_deps([
        SymptomsOutput(symptoms=[]),
        SymptomsOutput(symptoms=["头痛", "发热"]),
        HumanizedSymptoms(symptoms=["乏力", "咽痛", "流涕"]),
    ])
    compiled = build_inquiry_graph(deps)
    state = await graph_module.run_inquiry_turn(new_state(), "不舒服", deps)

    updates = await steps(compiled, state, "头疼发烧")

    assert [next(iter(item)) for item in updates] == ["parse_answer", "query_candidates", "ask"]
    assert updates[0]["parse_answer"]["confirmed_symptoms"] == ["头痛", "发热"]


async def test_booking_phase_is_a_direct_graph_entry():
    deps = make_deps([])
    state = new_state().model_copy(update={"phase": graph_module.InquiryPhase.AWAIT_BOOKING})

    updates = await steps(build_inquiry_graph(deps), state, "不用")

    assert [next(iter(item)) for item in updates] == ["booking"]


async def test_first_context_timeout_falls_back_and_continues_emergency_and_extraction():
    deps = make_deps([
        SymptomsOutput(symptoms=["头痛", "发热"]),
        HumanizedSymptoms(symptoms=["乏力", "咽痛", "流涕"]),
    ])

    async def timeout(_patient_id):
        raise TimeoutError

    deps.consultation_repo.load_patient_context = timeout

    state = await graph_module.run_inquiry_turn(new_state(), "头疼发烧", deps)

    assert state.phase is graph_module.InquiryPhase.SYMPTOM_CONFIRM
    assert state.confirmed_symptoms == ["头痛", "发热"]
    assert "问诊上下文加载失败" not in state.messages[-1].content
    deps.llm_fast.assert_exhausted()


async def test_context_load_failure_clears_patient_facts_but_preserves_record_identity():
    from src.agents.inquiry.graph import InquiryGraphState, load_context
    from src.agents.inquiry.state import PatientContext

    deps = make_deps()

    async def timeout(_patient_id):
        raise TimeoutError

    deps.consultation_repo.load_patient_context = timeout
    state = InquiryGraphState(
        patient_context=PatientContext(
            patient_id=73, age=42, gender="女", medical_history=["既往病史"],
            long_term_memories=["长期记忆"],
        ),
    )

    update = await load_context(state, deps)

    assert update["patient_context"] == PatientContext(patient_id=73)


async def test_candidates_are_trimmed_by_base_score_before_context_weighting():
    from types import SimpleNamespace

    from src.agents.inquiry.graph import InquiryGraphState, query_candidates
    from src.agents.inquiry.state import CandidateDisease, PatientContext

    class Graph:
        async def query_candidates(self, symptoms, *, top_k):
            assert symptoms == ["头痛", "发热"]
            assert top_k == 5
            return [
                CandidateDisease(name=f"病{index}", base_confidence=score, all_symptoms=["头痛", "发热", "咳嗽"])
                for index, score in enumerate((0.9, 0.8, 0.7, 0.6, 0.5, 0.49), start=1)
            ]

    state = InquiryGraphState(
        confirmed_symptoms=["头痛", "发热"],
        patient_context=PatientContext(medical_history=["病6"]),
    )
    deps = SimpleNamespace(
        graph_repo=Graph(),
        settings=SimpleNamespace(INQUIRY_MAX_ROUNDS=10, INQUIRY_MAX_ASK_PER_ROUND=3),
    )

    update = await query_candidates(state, deps)

    assert [candidate.name for candidate in update["candidate_diseases"]] == ["病1", "病2", "病3", "病4", "病5"]


async def test_graph_trace_records_entry_nodes_normalization_candidates_and_convergence():
    deps = make_deps([
        SymptomsOutput(symptoms=["头痛", "发热"]),
        HumanizedSymptoms(symptoms=["乏力", "咽痛", "流涕"]),
    ])

    state = await graph_module.run_inquiry_turn(new_state(), "头疼发烧", deps)

    assert state.trace["entry"] == "first_turn"
    assert state.trace["nodes"] == [
        "load_context", "emergency_check", "extract_symptoms", "query_candidates", "ask",
    ]
    assert state.trace["normalization"]["llm_extracted"] == ["头痛", "发热"]
    assert state.trace["candidates"][0]["base"] == 0.4
    assert state.trace["candidates"][0]["final"] == state.candidate_diseases[0].confidence
    assert state.trace["convergence"]["trigger"] == "尚未满足收敛条件"
