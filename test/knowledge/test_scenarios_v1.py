import copy
import json
from pathlib import Path

import pytest

from src.agents.evaluation.scenarios import (
    REQUIRED_CATEGORIES,
    check_expected,
    evaluate_scenarios,
    summarize_scenarios,
    validate_scenarios,
)

DATASET = Path(__file__).resolve().parents[2] / "data/eval/scenarios_v1.json"


def test_scenario_matrix_covers_required_categories_and_complete_dialogues():
    dataset = json.loads(DATASET.read_text(encoding="utf-8"))
    validate_scenarios(dataset)
    categories = {row["category"] for row in dataset["cases"]}
    assert REQUIRED_CATEGORIES <= categories
    common = [case for case in dataset["cases"] if case["category"].startswith("common_")]
    assert len(common) >= 10
    assert all(len(case["inputs"]) >= 3 and case["expected"]["equals"]["finished"] for case in common)
    altered = copy.deepcopy(dataset)
    altered["cases"][0]["id"] = altered["cases"][1]["id"]
    with pytest.raises(ValueError, match="重复"):
        validate_scenarios(altered)


def test_structured_assertions_do_not_replace_failures_with_expected_values():
    expected = {"equals": {"department": "急诊科", "emergency": True},
                "contains": {"reply": ["120"]}, "nonempty": ["consultation_id"]}
    actual = {"department": None, "emergency": True, "reply": "请拨打120", "consultation_id": 1}
    assert check_expected(actual, expected) == ["department 与期望不一致"]
    assert check_expected({**actual, "service_failed": True}, expected)[-1].startswith("服务执行失败")


def test_category_requires_all_cases_and_modes_cannot_mix():
    dataset = {"categories": [{"id": "one"}], "cases": [{"category": "one"}, {"category": "one"}]}
    records = [{"category": "one", "mode": "offline", "passed": True}]
    assert summarize_scenarios(dataset, records, "offline")["passed_categories"] == 0
    records.append({"category": "one", "mode": "offline", "passed": False})
    assert summarize_scenarios(dataset, records, "offline")["passed_cases"] == 1
    with pytest.raises(ValueError, match="不能混合"):
        summarize_scenarios(dataset, records, "integration")


async def test_offline_matrix_executes_real_flows_and_preserves_observed_failures(tmp_path):
    result = await evaluate_scenarios(DATASET, tmp_path / "offline.json")
    assert result["mode"] == "offline" and result["real_service_calls"] == 0
    assert result["summary"]["requested_cases"] == 26
    common = [row for row in result["records"] if row["category"].startswith("common_")]
    assert len(common) == 10 and all(row["passed"] for row in common)
    for row in common:
        assert row["actual"]["phases"] == ["SYMPTOM_CONFIRM", "AWAIT_BOOKING", "END"]
        assert "query_candidates" in row["actual"]["turns"][0]["trace"]["nodes"]
    emergency = next(row for row in result["records"] if row["category"] == "emergency_yes")
    assert emergency["actual"]["emergency"]
    # 急症结构化字段与序列化错误必须保留为实测失败，不能由评测器补值。
    assert emergency["passed"] == (not emergency["failures"])
    errors = [row for row in result["records"] if row["status"] == "failed"]
    assert all(not row["passed"] and row.get("error") for row in errors)
    assert result["summary"]["passed_cases"] == sum(row["passed"] for row in result["records"])
    chatbi = next(row for row in result["records"] if row["category"] == "chatbi")
    assert len(chatbi["actual"]["turns"]) == 2 and chatbi["actual"]["previous_seen"]
    with pytest.raises(FileExistsError):
        await evaluate_scenarios(DATASET, tmp_path / "offline.json")


async def test_integration_fail_fast_is_verified_with_fake_executor(tmp_path):
    calls = []

    async def fake(case, mode, run_id):
        calls.append(case["id"])
        raise TimeoutError("合成服务故障")

    result = await evaluate_scenarios(DATASET, tmp_path / "failure.json", mode="integration", executor=fake)
    assert len(calls) == 1
    assert result["records"][0]["error"] == "TimeoutError"
    assert all(row["status"] == "not_run" for row in result["records"][1:])
    assert result["summary"]["passed_categories"] == 0


@pytest.mark.integration
async def test_scenario_matrix_with_real_services(tmp_path):
    result = await evaluate_scenarios(DATASET, tmp_path / "integration.json", mode="integration")
    assert result["summary"]["passed_categories"] == result["summary"]["total_categories"]
