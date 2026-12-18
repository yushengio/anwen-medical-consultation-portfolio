from scripts import run_inquiry_evaluation


async def test_versioned_inquiry_eval_uses_actual_state_graph():
    dataset, records = await run_inquiry_evaluation.evaluate()
    assert dataset["version"] and len(records) == len(dataset["cases"])
    assert {row["route"] for row in records} >= {"emergency", "clarify", "conclude"}
    assert any(row["department"] == "呼吸内科" for row in records)
    assert all(row["passed"] for row in records)
