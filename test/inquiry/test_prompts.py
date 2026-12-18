import pytest

from src.agents.inquiry import prompts


@pytest.mark.parametrize(("name", "args", "expected"), [
    ("humanization_prompt", (["咽痛"],), "把这些症状改成患者容易理解的简短说法，保持一一对应：['咽痛']"),
    ("explanation_prompt", ("内科", ["头痛"], "感冒"),
     "用不超过150字解释症状为何建议就诊内科。不给用药建议，不用确诊或就是等确定措辞。症状=['头痛']，候选疾病=感冒"),
    ("booking_prompt", ("再想想",), "判断用户是否同意挂号，只返回 yes/no/unclear：再想想"),
    ("emergency_prompt", ("头疼",), "判断以下症状描述是否属于急症。只判断是否需立即急诊，不做诊断：头疼"),
    ("answer_prompt", (["咽痛"], "有"), "本轮询问症状=['咽痛']。解析用户回答：有"),
    ("extraction_prompt", ("头疼",), "从用户消息提取并标准化医学症状，无症状返回空列表：头疼"),
])
def test_central_prompts_preserve_original_model_input(name, args, expected):
    factory = getattr(prompts, name, None)
    assert callable(factory), f"缺少集中提示词入口：{name}"
    assert factory(*args) == expected
