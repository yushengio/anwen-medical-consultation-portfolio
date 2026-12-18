"""问诊纯规则逻辑，不依赖模型、数据库或网络。"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from enum import Enum
from typing import Iterable


@dataclass(frozen=True)
class Candidate:
    name: str
    all_symptoms: tuple[str, ...]
    confidence: float = 0.0
    easy_get: str = ""


class BookingIntent(str, Enum):
    YES = "yes"
    NO = "no"
    UNCLEAR = "unclear"


REFUSAL_WORDS = (
    "不用", "不需要", "不要", "不想", "不太想", "不挂", "不约", "不了", "算了",
    "先不", "暂不", "没必要", "无需", "别", "不太好",
)
ACCEPTANCE_WORDS = (
    "需要", "要", "好", "可以", "行", "是", "挂", "挂号", "预约", "约",
    "帮我挂", "帮我挂号", "帮我预约", "需要预约", "现在就挂",
)
EXIT_WORDS = ("不问了", "结束问诊", "退出问诊", "结束本次问诊", "停止问诊")
EMERGENCY_KEYWORDS = (
    "胸痛剧烈", "胸口剧痛", "喘不上气", "呼吸困难", "意识不清", "昏迷", "抽搐",
    "大出血", "吐血", "便血不止", "口角歪斜", "半边身子麻", "想自杀", "轻生",
)
# 仅用于已确认图谱症状，返回既有关键词；不把泛胸痛、发热或普通无力扩大为单项急症。
_EMERGENCY_GRAPH_TERMS = {
    # 呼吸窘迫是明确的呼吸障碍表述；不将仅有气短/气促都纳入单项判断。
    "呼吸困难": ("呼吸窘迫",),
    # 神志不清/模糊是意识不清的同义表述，不扩大到单独神志淡漠等描述。
    "意识不清": ("神志不清", "意识模糊", "神志模糊"),
    # 惊厥对应抽搐性发作；不将泛肌肉痉挛、抽动症或癫痫病名直接等同于发作。
    "抽搐": ("惊厥",),
    # 呕血是吐血的图谱术语，不扩大到普通牙龈/鼻出血或一般便血。
    "吐血": ("呕血",),
    # 嘴角下垂/口眼歪斜与口角歪斜同属面部歪斜表现；偏身麻木明确单侧感觉异常。
    "口角歪斜": ("口眼歪斜", "口角下垂"),
    "半边身子麻": ("偏身麻木",),
    # 图谱“自杀行为”明确对应既有自伤急症提示，不推断普通情绪低落。
    "想自杀": ("自杀行为",),
    "轻生": ("自杀行为",),
}
# NHS 肌肉跳动指引区分局部跳动和惊厥；仅排除这些完整图谱名称。
# 不影响患者原文关键词匹配，也不能吞掉伴随呼吸困难/昏迷等其他肯定症状。
# 睡觉时突然抽搐一下是入睡抽动；吐血痰表示痰中带血，不等同呕血。
_EMERGENCY_GRAPH_EXCLUSIONS = frozenset({
    "口角肌肉的抽搐", "面肌抽搐", "痛性脸抽搐", "腹肌肌肉抽搐",
    "睡觉时突然抽搐一下", "吐血痰",
})
# 参考卒中、心肺急症、热性惊厥及消化道出血等常见急症红旗组合，供分诊时保守升级。
EMERGENCY_COMBINATIONS = (
    ("胸痛", "呼吸困难"),
    ("头痛", "呕吐", "一侧肢体无力"),
    ("高热", "抽搐"),
    ("腹痛", "呕血"),
)
_EMERGENCY_SYMPTOM_ALIASES = {
    # 图谱的胸口疼痛、心前区疼痛同属胸部疼痛描述；仅在组合中与呼吸困难共同升级。
    "胸痛": ("胸痛", "胸口痛", "胸口疼", "胸口闪电疼痛", "一咳嗽胸口就疼", "心前区隐痛"),
    # 气促、呼吸窘迫补齐图谱近义表达；不把孤立的呼吸急促直接等同于呼吸困难。
    "呼吸困难": ("呼吸困难", "喘不上气", "气短", "气促", "呼吸窘迫"),
    # 图谱头痛及其部位/性质修饰词已被原别名包含，不扩大到一般头晕。
    "头痛": ("头痛", "头疼"),
    # 包含“恶心与呕吐”等确有呕吐的图谱词；单独恶心不作为呕吐。
    "呕吐": ("呕吐", "吐了"),
    # 偏瘫/对侧肢体偏瘫明确单侧运动受损；偏身麻木对应单侧感觉红旗（NHS 卒中症状指引）。
    # 四肢无力、上肢无力、下肢无力、对称性肌无力均不指明单侧，不加入。
    "一侧肢体无力": (
        "一侧肢体无力", "一侧无力", "半边身子无力", "单侧肢体无力", "偏瘫", "对侧肢体偏瘫", "偏身麻木",
    ),
    # 三个图谱词明确高温且原本已可由子串命中，显式列出便于对照；普通发热不等于高热。
    # 发热伴抽搐需及时评估；原文抽搐、已确认抽搐/惊厥均由单项急症判断升级，无需把发热改称高热。
    "高热": ("高热", "高烧", "反复高热", "中暑高热", "持续高烧"),
    # 图谱惊厥及其修饰词已覆盖；不扩大到儿童抽动症、热痉挛或局部肌肉痉挛。
    "抽搐": ("抽搐", "惊厥"),
    # 腹部疼痛覆盖图谱“上腹部疼痛”等同义部位描述。
    "腹痛": ("腹痛", "肚子疼", "肚子痛", "腹部疼痛"),
    # 反复呕血、新生儿呕血和便血等已覆盖，保留吐血口语，不扩大到单独咯血。
    "呕血": ("呕血", "吐血"),
}


def symptom_match_confidence(
    matched_symptoms: Iterable[str], all_symptoms: Iterable[str]
) -> float:
    matched = set(matched_symptoms)
    disease = set(all_symptoms)
    return len(matched & disease) / len(disease) if disease else 0.0


def is_core_symptom(symptom: str, candidates: Iterable[Candidate]) -> bool:
    owners = sum(symptom in candidate.all_symptoms for candidate in candidates)
    return owners == 1


def matches_easy_get(easy_get: str, age: int | None, gender: str | None) -> bool:
    text = easy_get or ""
    if age is not None:
        if age < 14 and any(word in text for word in ("儿童", "小儿", "婴幼儿", "婴儿")):
            return True
        if age >= 60 and any(word in text for word in ("老年", "中老年")):
            return True
    if gender == "女" and any(word in text for word in ("女性", "妇女", "孕妇")):
        return True
    return gender == "男" and "男性" in text


def weighted_confidence(
    base: float,
    disease_name: str,
    candidates: Iterable[Candidate],
    denied_symptoms: Iterable[str],
    medical_history: Iterable[str] = (),
    long_term_memories: Iterable[str] = (),
    age: int | None = None,
    gender: str | None = None,
    easy_get: str = "",
) -> float:
    return confidence_breakdown(
        base, disease_name, candidates, denied_symptoms, medical_history, long_term_memories,
        age, gender, easy_get,
    )["final"]


def confidence_breakdown(
    base: float,
    disease_name: str,
    candidates: Iterable[Candidate],
    denied_symptoms: Iterable[str],
    medical_history: Iterable[str] = (),
    long_term_memories: Iterable[str] = (),
    age: int | None = None,
    gender: str | None = None,
    easy_get: str = "",
) -> dict[str, float]:
    candidates = list(candidates)
    history = 0.15 if any(disease_name in item for item in medical_history) else 0.0
    memory = 0.10 if any(disease_name in item for item in long_term_memories) else 0.0
    susceptible = 0.05 if matches_easy_get(easy_get, age, gender) else 0.0
    target = next((candidate for candidate in candidates if candidate.name == disease_name), None)
    denied = 0.20 if target and any(
        symptom in target.all_symptoms and is_core_symptom(symptom, candidates)
        for symptom in denied_symptoms
    ) else 0.0
    final = round(max(0.0, min(1.0, base + history + memory + susceptible - denied)), 4)
    return {
        "base": round(base, 4), "history": history, "long_term_memory": memory,
        "susceptibility": susceptible, "denied_core_symptom": -denied, "final": final,
    }


def rank_candidates(candidates: Iterable[Candidate]) -> list[Candidate]:
    return sorted(candidates, key=lambda candidate: (-candidate.confidence, candidate.name))


def check_convergence(
    candidates: list[Candidate],
    confirmed_symptoms: Iterable[str],
    ask_issued: bool,
    current_round: int,
    max_rounds: int = 10,
) -> tuple[bool, bool, bool]:
    """返回 (收敛/结论, force_conclude, low_discrimination)。"""
    if not candidates:
        return False, False, False
    if current_round >= max_rounds:
        return True, True, False
    if len(set(confirmed_symptoms)) < 2 or not ask_issued:
        return False, False, False
    ordered = rank_candidates(candidates)
    top1 = ordered[0].confidence
    if top1 >= 0.70:
        return True, False, False
    if len(ordered) > 1 and top1 - ordered[1].confidence + 1e-9 >= 0.30:
        return True, False, False
    if current_round >= 5 and len(ordered) >= 5 and top1 - ordered[4].confidence < 0.05:
        return True, False, True
    return False, False, False


def select_question_symptoms(
    candidates: Iterable[Candidate],
    confirmed: Iterable[str] = (),
    denied: Iterable[str] = (),
    asked: Iterable[str] = (),
    limit: int = 3,
) -> list[str]:
    candidates = list(candidates)
    owners: Counter[str] = Counter()
    highest_confidence: dict[str, float] = {}
    for candidate in candidates:
        for symptom in set(candidate.all_symptoms):
            owners[symptom] += 1
            highest_confidence[symptom] = max(highest_confidence.get(symptom, 0.0), candidate.confidence)
    excluded = set(confirmed) | set(denied) | set(asked)
    available = (symptom for symptom in owners if symptom not in excluded)
    ordered = sorted(available, key=lambda symptom: (owners[symptom], -highest_confidence[symptom], symptom))
    return ordered[: max(0, limit)]


def booking_intent(message: str) -> BookingIntent:
    text = "".join(char for char in message if not char.isspace() and not unicodedata.category(char).startswith("P"))
    if (any(word in text for word in REFUSAL_WORDS)
            or text == "不好意思" or re.search(r"不(?:要|想|挂|约|好|行|可以)", text)):
        return BookingIntent.NO
    if any(phrase in message for phrase in ("没想好", "还没决定", "再考虑", "想一想")):
        return BookingIntent.UNCLEAR
    compact = re.sub("[嗯啊吧呢的了]", "", text)
    if re.fullmatch("(?:" + "|".join(ACCEPTANCE_WORDS) + ")+", compact):
        return BookingIntent.YES
    return BookingIntent.UNCLEAR


def contains_exit_word(message: str) -> bool:
    return any(word in message for word in EXIT_WORDS)


def find_emergency_keyword(message: str, confirmed_symptoms: Iterable[str] = ()) -> str | None:
    # 患者原文保持原有匹配和优先级，图谱排除表不改变原文的安全行为。
    keyword = next((word for word in EMERGENCY_KEYWORDS if word in message), None)
    if keyword:
        return keyword
    # 仅接收肯定症状，不读取 denied/unsure；排除完整词名后再作单项和既有组合判断。
    # 物化一次以支持生成器，避免单项扫描耗尽后漏掉组合；精确排除不遮蔽其他急症症状。
    confirmed_symptoms = tuple(name for name in confirmed_symptoms if name not in _EMERGENCY_GRAPH_EXCLUSIONS)
    for word in EMERGENCY_KEYWORDS:
        terms = (word, *_EMERGENCY_GRAPH_TERMS.get(word, ()))
        if any(term in name for name in confirmed_symptoms for term in terms):
            return word
    text = message + " " + " ".join(confirmed_symptoms)
    for combination in EMERGENCY_COMBINATIONS:
        if all(any(alias in text for alias in _EMERGENCY_SYMPTOM_ALIASES[symptom]) for symptom in combination):
            return " + ".join(combination)
    return None


def split_long_term_memory(message: str) -> tuple[str, list[str]]:
    marker = "[长期记忆]"
    if marker not in message:
        return message.strip(), []
    original, memories = message.split(marker, 1)
    return original.rstrip(), [memories.strip()] if memories.strip() else []
