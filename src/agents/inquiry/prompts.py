"""实际问诊调用的提示词，集中维护并保持模型输入文字稳定。"""


def humanization_prompt(questions: list[str]) -> str:
    return f"把这些症状改成患者容易理解的简短说法，保持一一对应：{questions}"


def explanation_prompt(department: str, symptoms: list[str], disease: str) -> str:
    return (
        f"用不超过150字解释症状为何建议就诊{department}。不给用药建议，不用确诊或就是等确定措辞。"
        f"症状={symptoms}，候选疾病={disease}"
    )


def booking_prompt(message: str) -> str:
    return f"判断用户是否同意挂号，只返回 yes/no/unclear：{message}"


def emergency_prompt(message: str) -> str:
    return f"判断以下症状描述是否属于急症。只判断是否需立即急诊，不做诊断：{message}"


def answer_prompt(questions: list[str], message: str) -> str:
    return f"本轮询问症状={questions}。解析用户回答：{message}"


def extraction_prompt(message: str) -> str:
    return f"从用户消息提取并标准化医学症状，无症状返回空列表：{message}"
