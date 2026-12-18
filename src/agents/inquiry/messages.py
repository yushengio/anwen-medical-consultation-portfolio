"""面向患者的固定安全文案与问诊结论模板。"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable

DISCLAIMER = "以上内容由 AI 根据您描述的症状生成，仅供分诊参考，不能作为诊断依据，请以医生面诊结果为准。如果症状加重，请立即就医。"
EXIT_MESSAGE = "好的，已结束本次问诊。如有需要可以随时重新描述症状。"
NO_MATCH_MESSAGE = (
    "根据您描述的症状，我暂时无法在知识库中找到匹配的疾病。\n\n"
    "这可能是因为症状较为罕见，或者需要更多信息。\n"
    "建议您直接前往医院就诊，由医生进行面诊判断。"
)
CLARIFY_EXHAUSTED_MESSAGE = "我暂时没能从您的描述中识别出具体症状。建议您直接到医院普通内科或全科就诊，由医生面诊判断。"
EMERGENCY_MESSAGE = "根据您描述的症状，这可能是紧急情况。请立即拨打 120 或前往最近医院的急诊科就诊。\n\n" + DISCLAIMER
BOOKING_QUESTION = '需要我现在帮您预约{department}吗？请回复“需要”或“不用”。'
BOOKING_REASK = '需要我帮您预约吗？请回复“需要”或“不用”。'
BOOKING_DECLINED = "好的，您可以随时回来预约。如果症状加重，请及时就医。"


def render_symptom_questions(symptoms: Iterable[str]) -> str:
    numbered = ("①", "②", "③", "④", "⑤", "⑥", "⑦", "⑧", "⑨", "⑩")
    lines = ["我再问您几个症状，您看有没有："]
    lines.extend(f"{numbered[index]} {symptom}" for index, symptom in enumerate(symptoms))
    lines.append("有的话告诉我哪些有，没有的不用说。")
    return "\n".join(lines)


def resolve_department(top_department: str | None, candidates: Iterable[object]) -> str:
    if top_department:
        return top_department
    departments = [getattr(candidate, "department", "") for candidate in candidates]
    available = [department for department in departments if department]
    return Counter(available).most_common(1)[0][0] if available else "内科"


def confidence_level(confidence: float) -> str:
    if confidence >= 0.70:
        return "较高"
    if confidence >= 0.40:
        return "中等"
    return "较低"


def render_conclusion(
    confirmed_symptoms: Iterable[str],
    primary_disease: str,
    confidence_level: str,
    suspected_diseases: Iterable[str],
    department: str,
    checks: Iterable[str],
    explanation: str = "",
    unmatched_symptoms: Iterable[str] = (),
    force_conclude: bool = False,
    low_discrimination: bool = False,
) -> str:
    checks = list(checks)
    lines = [f"根据您描述的症状（{'、'.join(confirmed_symptoms)}），初步分析如下：", ""]
    lines.append(f"· 可能相关的疾病：{primary_disease}（可能性：{confidence_level}）")
    suspected = list(suspected_diseases)
    lines.append(f"· 需要一并排除：{'、'.join(suspected) if suspected else '暂无'}")
    lines.append(f"· 建议就诊科室：{department}")
    lines.append(f"· 可能需要的检查：{'、'.join(checks) if checks else '暂无'}")
    unmatched = list(unmatched_symptoms)
    if unmatched:
        lines.append(f"· 以下症状未在知识库中匹配，已记录供医生参考：{'、'.join(unmatched)}")
    if force_conclude:
        lines.append("· 信息有限，建议就诊后进一步确认")
    if low_discrimination:
        lines.append("· 多种疾病可能性接近")
    if explanation:
        lines.extend(("", f"简要说明：{explanation[:150]}"))
    lines.extend(("", DISCLAIMER, "", BOOKING_QUESTION.format(department=department)))
    return "\n".join(lines)
