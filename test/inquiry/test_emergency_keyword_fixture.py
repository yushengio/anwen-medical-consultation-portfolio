import json
from pathlib import Path

import pytest

from src.agents.inquiry.rules import (
    _EMERGENCY_GRAPH_EXCLUSIONS,
    _EMERGENCY_GRAPH_TERMS,
    EMERGENCY_KEYWORDS,
    find_emergency_keyword,
)

FIXTURE = json.loads((Path(__file__).resolve().parents[1] / "fixtures/emergency_graph_keywords.json").read_text(encoding="utf-8"))
# 这些词当前图谱没有相同严重程度的规范表达，仅保留患者原文入口。
ORAL_ONLY = {"胸痛剧烈", "胸口剧痛", "喘不上气", "大出血", "便血不止"}
EXCLUDED = set(_EMERGENCY_GRAPH_EXCLUSIONS)
RETAINED_FOR_REVIEW = {
    "镇静、麻醉剂所致昏迷", "睁眼昏迷", "口眼歪斜", "口角下垂", "偏身麻木", "阵发性夜间呼吸困难",
}


@pytest.mark.parametrize("keyword", EMERGENCY_KEYWORDS)
def test_each_keyword_has_graph_hits_or_documented_oral_only_reason(keyword):
    terms = FIXTURE["keywords"][keyword]
    assert set(terms) == {keyword, *_EMERGENCY_GRAPH_TERMS.get(keyword, ())}
    assert any(terms.values()) or keyword in ORAL_ONLY


def test_only_documented_oral_keywords_have_no_graph_matches():
    assert set(FIXTURE["keywords"]) == set(EMERGENCY_KEYWORDS)
    assert {key for key, terms in FIXTURE["keywords"].items() if not any(terms.values())} == ORAL_ONLY


@pytest.mark.parametrize(
    ("keyword", "name"),
    [(keyword, name) for keyword, terms in FIXTURE["keywords"].items() for names in terms.values() for name in names],
)
def test_each_reviewed_graph_hit_has_expected_emergency_policy(keyword, name):
    result = find_emergency_keyword("有", [name])
    if name in EXCLUDED:
        assert result is None
    else:
        assert result in EMERGENCY_KEYWORDS


@pytest.mark.parametrize("name", sorted(RETAINED_FOR_REVIEW))
def test_uncertain_graph_names_are_conservatively_retained(name):
    all_hits = {hit for terms in FIXTURE["keywords"].values() for names in terms.values() for hit in names}
    assert name in all_hits
    assert name not in EXCLUDED
    assert find_emergency_keyword("有", [name]) in EMERGENCY_KEYWORDS
