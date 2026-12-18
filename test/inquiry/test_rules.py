import pytest

from src.agents.inquiry.rules import (
    BookingIntent,
    Candidate,
    booking_intent,
    check_convergence,
    contains_exit_word,
    find_emergency_keyword,
    is_core_symptom,
    matches_easy_get,
    rank_candidates,
    select_question_symptoms,
    split_long_term_memory,
    weighted_confidence,
)


def test_base_confidence_divides_matched_symptoms_by_disease_symptoms():
    from src.agents.inquiry.rules import symptom_match_confidence

    assert symptom_match_confidence(["发热", "头痛"], ["发热", "头痛", "咳嗽"]) == pytest.approx(2 / 3)
    assert symptom_match_confidence(["未知"], []) == 0


def test_weighting_history_memory_easy_get_and_core_denial():
    candidate = Candidate("流行性感冒", ("发热", "咳嗽"), easy_get="儿童和老年人")
    candidates = [candidate]
    base = 0.5
    assert weighted_confidence(base, candidate.name, candidates, [], medical_history=["曾患流行性感冒"]) == 0.65
    assert weighted_confidence(base, candidate.name, candidates, [], long_term_memories=["流行性感冒病史"]) == 0.60
    assert weighted_confidence(base, candidate.name, candidates, [], age=10, easy_get=candidate.easy_get) == 0.55
    assert weighted_confidence(base, candidate.name, candidates, ["发热"]) == 0.3
    assert is_core_symptom("发热", candidates)
    assert not is_core_symptom("发热", [candidate, Candidate("感冒", ("发热",))])


def test_weighted_confidence_clamps_to_zero_and_one_and_rank_is_stable():
    only = [Candidate("甲病", ("核心",))]
    assert weighted_confidence(0.1, "甲病", only, ["核心"]) == 0.0
    assert weighted_confidence(0.9, "甲病", only, [], medical_history=["甲病"], long_term_memories=["甲病"], age=8, easy_get="儿童") == 1.0
    tied = rank_candidates([Candidate("乙病", (), 0.5), Candidate("甲病", (), 0.5)])
    assert [candidate.name for candidate in tied] == ["乙病", "甲病"]


@pytest.mark.parametrize(
    ("easy_get", "age", "gender", "expected"),
    [
        ("儿童", 13, None, True),
        ("小儿", 14, None, False),
        ("婴幼儿", 2, None, True),
        ("婴儿", 1, None, True),
        ("老年人", 60, None, True),
        ("中老年人", 59, None, False),
        ("女性患者", None, "女", True),
        ("妇女", None, "女", True),
        ("孕妇", None, "女", True),
        ("男性患者", None, "男", True),
        ("儿童女性", None, None, False),
    ],
)
def test_easy_get_rules(easy_get, age, gender, expected):
    assert matches_easy_get(easy_get, age, gender) is expected


def test_convergence_all_six_branches_and_force_conclude():
    one = Candidate("单病", (), 1.0)
    assert check_convergence([], ["发热", "头痛"], True, 1) == (False, False, False)
    assert check_convergence([one], ["发热"], True, 1) == (False, False, False)
    assert check_convergence([one], ["发热", "头痛"], False, 1) == (False, False, False)
    assert check_convergence([one], ["发热", "头痛"], True, 1) == (True, False, False)
    assert check_convergence([Candidate("甲", (), 0.8), Candidate("乙", (), 0.49)], ["a", "b"], True, 2) == (True, False, False)
    close = [Candidate(str(index), (), 0.6 - index * 0.005) for index in range(5)]
    assert check_convergence(close, ["a", "b"], True, 5) == (True, False, True)
    assert check_convergence([Candidate("甲", (), 0.5), Candidate("乙", (), 0.4)], ["a", "b"], True, 3) == (False, False, False)
    assert check_convergence([one], ["a"], False, 10) == (True, True, False)
    assert check_convergence([Candidate("甲", (), 0.70), Candidate("乙", (), 0.2)], ["a", "b"], True, 2) == (True, False, False)
    assert check_convergence([Candidate("甲", (), 0.69), Candidate("乙", (), 0.39)], ["a", "b"], True, 2) == (True, False, False)


def test_question_selection_three_keys_and_exclusions():
    candidates = [
        Candidate("高置信", ("乙", "共通", "已确认", "已否认", "已问"), 0.9),
        Candidate("低置信", ("乙", "共通", "甲"), 0.4),
        Candidate("同置信", ("共通", "甲"), 0.9),
    ]
    assert select_question_symptoms(candidates, ["已确认"], ["已否认"], ["已问"], 3) == ["乙", "甲", "共通"]


@pytest.mark.parametrize(
    ("message", "expected"),
    [("不需要", BookingIntent.NO), ("需要", BookingIntent.YES), ("嗯我想想", BookingIntent.UNCLEAR), ("不用了但需要", BookingIntent.NO)],
)
def test_booking_intent_refusal_precedes_acceptance(message, expected):
    assert booking_intent(message) is expected


@pytest.mark.parametrize("message", [
    "不要挂号", "我不要", "不太想挂", "没必要", "不约了", "我觉得不太好", "不用了",
    "暂时不需要了", "算了吧", "先不", "不好意思", "别帮我预约", "不可以", "不行",
])
def test_booking_refusals_are_never_accepted(message):
    assert booking_intent(message) is BookingIntent.NO


@pytest.mark.parametrize("message", [
    "需要", "好的", "可以", "要", "是的", "帮我挂号", "好，现在就挂", "需要。", "嗯，好的",
])
def test_only_short_explicit_agreements_are_accepted(message):
    assert booking_intent(message) is BookingIntent.YES


@pytest.mark.parametrize("message", [
    "嗯我想想", "还没想好", "再考虑一下", "这个挂号费多少", "好像应该先了解一下预约规则",
])
def test_questions_and_hesitation_require_clarification(message):
    assert booking_intent(message) is BookingIntent.UNCLEAR


def test_exit_and_emergency_keywords():
    assert contains_exit_word("我不问了")
    assert not contains_exit_word("还有点头疼")
    keywords = (
        "胸痛剧烈", "胸口剧痛", "喘不上气", "呼吸困难", "意识不清", "昏迷", "抽搐", "大出血",
        "吐血", "便血不止", "口角歪斜", "半边身子麻", "想自杀", "轻生",
    )
    assert all(find_emergency_keyword(keyword) == keyword for keyword in keywords)


def test_emergency_combinations_match_current_and_confirmed_symptoms():
    assert find_emergency_keyword("我胸痛，同时呼吸困难")
    assert find_emergency_keyword("我现在一侧肢体无力", ["头痛", "呕吐"])
    assert find_emergency_keyword("头痛、呕吐，且一侧肢体无力")
    assert find_emergency_keyword("高热伴抽搐")
    assert find_emergency_keyword("腹痛和呕血")


def test_incomplete_emergency_combination_does_not_match():
    assert find_emergency_keyword("头痛并呕吐") is None


def test_long_term_memory_is_split_from_original_text():
    assert split_long_term_memory("我头疼 [长期记忆] 有偏头痛病史") == ("我头疼", ["有偏头痛病史"])
    assert split_long_term_memory("只有原始消息") == ("只有原始消息", [])
