import random
from collections import Counter

from scripts import seed_demo_data


def test_seed_plans_exact_counts_with_independent_non_emergency_urgency():
    planner = getattr(seed_demo_data, "plan_status_and_urgency", None)
    assert callable(planner), "缺少独立紧急程度抽样"
    plan = planner(random.Random(20261128), 2000)
    assert len(plan) == 2000
    assert Counter(status for status, _ in plan) == {"booked": 1400, "declined": 500, "emergency": 100}
    assert Counter(urgency for _, urgency in plan) == {"normal": 1640, "urgent": 260, "emergency": 100}
    assert all((status == "emergency") == (urgency == "emergency") for status, urgency in plan)
    assert {urgency for status, urgency in plan if status == "declined"} == {"normal", "urgent"}
    assert {urgency for status, urgency in plan if status == "booked"} == {"normal", "urgent"}
    assert plan == planner(random.Random(20261128), 2000)
