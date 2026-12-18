"""用虚构场景和受控模型替身评估真实问诊状态图。"""
import argparse
import asyncio
import json
from pathlib import Path
from statistics import mean

from src.agents.inquiry.graph import (
    AnswerParse,
    BriefExplanation,
    EmergencyCheck,
    HumanizedSymptoms,
    run_inquiry_turn,
)
from src.agents.inquiry.rules import find_emergency_keyword
from src.agents.inquiry.state import InquiryPhase, InquiryState
from src.agents.inquiry.symptom_normalizer import SymptomsOutput

DATASET = Path(__file__).resolve().parents[1] / "data/eval/inquiry_v1.json"
KNOWN = ("发热", "头痛", "流涕", "咽痛", "腹痛", "腹泻", "恶心")


async def evaluate(path: Path = DATASET) -> tuple[dict, list[dict]]:
    from test.inquiry.test_graph_scenarios import make_deps

    dataset = json.loads(path.read_text(encoding="utf-8"))
    rows = []
    for case in dataset["cases"]:
        inputs = case["messages"]
        deps = make_deps()
        state = InquiryState(user_id="evaluation", session_id=case["id"])
        route = "end"
        for turn, message in enumerate(inputs):
            if not find_emergency_keyword(message):
                confirmed = [symptom for symptom in KNOWN if symptom in message]
                if state.phase in {InquiryPhase.NEW, InquiryPhase.CLARIFY}:
                    if turn == 0:
                        deps.llm_fast = type(deps.llm_fast)([EmergencyCheck(is_emergency=False),
                                                           SymptomsOutput(symptoms=confirmed), HumanizedSymptoms(symptoms=[])])
                    else:
                        deps.llm_fast = type(deps.llm_fast)([SymptomsOutput(symptoms=confirmed), HumanizedSymptoms(symptoms=[])])
                elif state.phase == InquiryPhase.SYMPTOM_CONFIRM:
                    asked = state.pending_ask_symptoms
                    deps.llm_fast = type(deps.llm_fast)([
                        AnswerParse(confirmed=[value for value in confirmed if value in asked],
                                    denied=[value for value in asked if value not in confirmed],
                                    new_symptoms=[value for value in confirmed if value not in asked]),
                        HumanizedSymptoms(symptoms=[]),
                    ])
                deps.llm_strong = type(deps.llm_strong)([BriefExplanation(explanation="")])
            state = await run_inquiry_turn(state, message, deps)
            if state.result and state.result.urgency_level == "emergency":
                route = "emergency"
                break
            if state.phase == InquiryPhase.AWAIT_BOOKING:
                route = "conclude"
                break
            if state.phase == InquiryPhase.END:
                route = "end"
                break
            route = "clarify" if state.phase == InquiryPhase.CLARIFY else "followup"
        department = state.result.department if state.result and state.result.department else None
        rows.append({
            "id": case["id"], "messages": inputs, "department": department,
            "expected_department": case.get("department"), "route": route, "expected_route": case["route"],
            "rounds": state.round, "passed": route == case["route"] and (
                not case.get("department") or department == case["department"]
            ),
        })
    return dataset, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    dataset, rows = asyncio.run(evaluate())
    departments = [row for row in rows if row["expected_department"]]
    emergencies = [row for row in rows if row["expected_route"] == "emergency"]
    result = {
        "dataset": dataset["version"], "mode": "offline_stub", "records": rows,
        "summary": {
            "route_hits": sum(row["route"] == row["expected_route"] for row in rows),
            "department_hits": sum(row["department"] == row["expected_department"] for row in departments),
            "department_cases": len(departments), "emergency_hits": sum(row["route"] == "emergency" for row in emergencies),
            "emergency_cases": len(emergencies), "mean_followup_rounds": mean(row["rounds"] for row in rows),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(result["summary"])
    if not all(row["passed"] for row in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
