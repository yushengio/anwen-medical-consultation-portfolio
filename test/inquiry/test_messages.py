from src.agents.inquiry.messages import (
    BOOKING_QUESTION,
    CLARIFY_EXHAUSTED_MESSAGE,
    DISCLAIMER,
    EXIT_MESSAGE,
    NO_MATCH_MESSAGE,
    confidence_level,
    render_conclusion,
    render_symptom_questions,
    resolve_department,
)


def test_symptom_question_template_uses_fixed_copy():
    text = render_symptom_questions(["流鼻涕", "咽痛", "肌肉酸痛"])
    assert text == "我再问您几个症状，您看有没有：\n① 流鼻涕\n② 咽痛\n③ 肌肉酸痛\n有的话告诉我哪些有，没有的不用说。"


def test_confidence_is_displayed_as_a_level():
    assert confidence_level(0.70) == "较高"
    assert confidence_level(0.40) == "中等"
    assert confidence_level(0.39) == "较低"


def test_conclusion_markers_disclaimer_and_explanation_are_conditional():
    result = render_conclusion(
        ["发热", "头痛"], "感冒", "中等", ["流感"], "呼吸内科", ["血常规"],
        explanation="症状与上呼吸道感染相符。", unmatched_symptoms=["耳鸣"],
        force_conclude=True, low_discrimination=True,
    )
    assert "· 以下症状未在知识库中匹配，已记录供医生参考：耳鸣" in result
    assert "· 信息有限，建议就诊后进一步确认" in result
    assert "· 多种疾病可能性接近" in result
    assert "简要说明：症状与上呼吸道感染相符。" in result
    assert DISCLAIMER in result
    assert BOOKING_QUESTION.format(department="呼吸内科") in result

    plain = render_conclusion(["发热"], "感冒", "较低", [], "内科", [])
    assert "未在知识库中匹配" not in plain
    assert "信息有限" not in plain
    assert "多种疾病可能性接近" not in plain
    assert "简要说明" not in plain
    assert DISCLAIMER in plain


def test_department_fallback_and_fixed_messages():
    class Item:
        def __init__(self, department):
            self.department = department

    assert resolve_department("呼吸内科", []) == "呼吸内科"
    assert resolve_department("", [Item("内科"), Item("内科"), Item("儿科")]) == "内科"
    assert resolve_department("", [Item(""), Item("")]) == "内科"
    assert "结束本次问诊" in EXIT_MESSAGE
    assert "无法在知识库中找到匹配" in NO_MATCH_MESSAGE
    assert "连续澄清" not in CLARIFY_EXHAUSTED_MESSAGE and "建议您直接到医院" in CLARIFY_EXHAUSTED_MESSAGE
