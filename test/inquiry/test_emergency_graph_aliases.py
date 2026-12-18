import json
from pathlib import Path

import pytest

from src.agents.inquiry.rules import (
    _EMERGENCY_SYMPTOM_ALIASES,
    EMERGENCY_COMBINATIONS,
    find_emergency_keyword,
)

FIXTURE = json.loads((Path(__file__).resolve().parents[1] / "fixtures/emergency_graph_symptoms.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("standard", list(dict.fromkeys(symptom for combo in EMERGENCY_COMBINATIONS for symptom in combo)))
def test_each_emergency_symptom_has_a_matching_real_graph_name(standard):
    graph_names = FIXTURE["symptoms"][standard]

    assert graph_names
    assert any(alias in name for name in graph_names for alias in _EMERGENCY_SYMPTOM_ALIASES[standard])


@pytest.mark.parametrize("name", ["偏瘫", "对侧肢体偏瘫", "偏身麻木"])
def test_graph_unilateral_red_flags_complete_neurological_combination(name):
    assert name in FIXTURE["symptoms"]["一侧肢体无力"]
    expected = "半边身子麻" if name == "偏身麻木" else "头痛 + 呕吐 + 一侧肢体无力"
    assert find_emergency_keyword("有", ["头痛", "呕吐", name]) == expected


@pytest.mark.parametrize("name", ["四肢无力", "上肢无力", "下肢无力", "对称性肌无力"])
def test_graph_general_weakness_does_not_complete_unilateral_combination(name):
    assert name in FIXTURE["symptoms"]["一侧肢体无力"]
    assert find_emergency_keyword("有", ["头痛", "呕吐", name]) is None


@pytest.mark.parametrize("name", ["反复高热", "中暑高热", "持续高烧"])
def test_graph_explicit_high_temperature_completes_convulsion_combination(name):
    assert name in FIXTURE["symptoms"]["高热"]
    assert any(alias in name for alias in _EMERGENCY_SYMPTOM_ALIASES["高热"])
    assert find_emergency_keyword("有", [name, "惊厥"]) == "抽搐"


@pytest.mark.parametrize("name", ["小儿发热", "持续性发热", "发热伴寒战", "不明原因发热"])
def test_generic_fever_is_not_an_alias_for_high_temperature(name):
    assert name in FIXTURE["symptoms"]["高热"]
    assert not any(alias in name for alias in _EMERGENCY_SYMPTOM_ALIASES["高热"])
    assert find_emergency_keyword("有", [name]) is None
    assert find_emergency_keyword("有", [name, "惊厥"]) == "抽搐"


def test_fever_with_convulsion_in_current_message_keeps_existing_urgent_keyword():
    assert find_emergency_keyword("孩子发热而且抽搐") == "抽搐"


@pytest.mark.parametrize(
    ("standard", "name", "symptoms", "expected"),
    [
        ("胸痛", "胸口闪电疼痛", ["胸口闪电疼痛", "呼吸困难"], "呼吸困难"),
        ("胸痛", "一咳嗽胸口就疼", ["一咳嗽胸口就疼", "呼吸困难"], "呼吸困难"),
        ("胸痛", "心前区隐痛", ["心前区隐痛", "呼吸困难"], "呼吸困难"),
        ("呼吸困难", "活动后气促", ["胸痛", "活动后气促"], "胸痛 + 呼吸困难"),
        ("呼吸困难", "心源性呼吸窘迫", ["胸痛", "心源性呼吸窘迫"], "呼吸困难"),
        ("腹痛", "上腹部疼痛", ["上腹部疼痛", "呕血"], "吐血"),
        ("呕吐", "恶心与呕吐", ["头痛", "恶心与呕吐", "偏瘫"], "头痛 + 呕吐 + 一侧肢体无力"),
    ],
)
def test_graph_equivalent_terms_are_covered(standard, name, symptoms, expected):
    assert name in FIXTURE["symptoms"][standard]
    assert any(alias in name for alias in _EMERGENCY_SYMPTOM_ALIASES[standard])
    assert find_emergency_keyword("有", symptoms) == expected


@pytest.mark.parametrize("name", ["热痉挛", "腓肠肌痉挛", "儿童抽动症"])
def test_local_spasms_and_tics_are_not_convulsion_aliases(name):
    assert name in FIXTURE["symptoms"]["抽搐"]
    assert find_emergency_keyword("有", ["反复高热", name]) is None


def test_fast_breathing_alone_is_not_equated_with_dyspnea():
    assert "呼吸急促" in FIXTURE["symptoms"]["呼吸困难"]
    assert find_emergency_keyword("有", ["胸痛", "呼吸急促"]) is None
