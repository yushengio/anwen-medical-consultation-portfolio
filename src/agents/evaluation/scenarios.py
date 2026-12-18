"""场景矩阵校验、逐例断言与分类统计，离线/真实结果不合并。"""

import asyncio
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from src.agents.evaluation.scenario_backend import run_scenario

WORKFLOWS = {"inquiry", "drug", "prescription", "report", "doc_rag", "graph_rag", "nl2sql", "chatbi"}
REQUIRED_CATEGORIES = {
    "emergency_keyword", "emergency_combination", "emergency_yes", "exit", "insufficient", "graph_missing",
    "drug", "prescription_dosage", "prescription_interaction", "prescription_allergy", "prescription_duplicate",
    "report", "knowledge_document", "knowledge_graph", "knowledge_statistics", "chatbi",
}


def nested(value, path):
    for part in path.split("."):
        if isinstance(value, dict):
            value = value[part]
        elif isinstance(value, list):
            value = value[int(part)]
        else:
            raise KeyError(path)
    return value


def check_expected(actual: dict, expected: dict) -> list[str]:
    failures = []
    for path, value in expected.get("equals", {}).items():
        try:
            if nested(actual, path) != value:
                failures.append(f"{path} 与期望不一致")
        except (KeyError, IndexError, ValueError):
            failures.append(f"缺少字段 {path}")
    for path, values in expected.get("contains", {}).items():
        try:
            found = nested(actual, path)
            for value in values:
                if value not in found:
                    failures.append(f"{path} 缺少 {value}")
        except (KeyError, IndexError, TypeError, ValueError):
            failures.append(f"无法检查字段 {path}")
    for path in expected.get("nonempty", []):
        try:
            if not nested(actual, path):
                failures.append(f"字段为空 {path}")
        except (KeyError, IndexError, ValueError):
            failures.append(f"缺少字段 {path}")
    if actual.get("service_failed"):
        failures.append("服务执行失败，不能按正常业务结果计数")
    return failures


def validate_scenarios(dataset: dict) -> None:
    cases = dataset.get("cases", [])
    categories = {item["id"] for item in dataset.get("categories", [])}
    if not dataset.get("version") or len(categories) < 26 or len(categories) != len(dataset.get("categories", [])):
        raise ValueError("缺少版本或类别不完整/重复")
    if not REQUIRED_CATEGORIES.issubset(categories) or sum(name.startswith("common_") for name in categories) < 10:
        raise ValueError("缺少必需场景类别")
    ids = [case.get("id") for case in cases]
    if any(not value for value in ids) or len(set(ids)) != len(ids):
        raise ValueError("场景 id 缺失或重复")
    for case in cases:
        if case.get("category") not in categories or case.get("workflow") not in WORKFLOWS:
            raise ValueError("场景类别或执行入口无效")
        if not case.get("inputs") or not all(isinstance(value, str) and value.strip() for value in case["inputs"]):
            raise ValueError("场景输入为空")
        equals = case.get("expected", {}).get("equals", {})
        if not {"route", "department", "emergency"}.issubset(equals):
            raise ValueError("场景必须声明路由、科室与急症期望")
    if categories != {case["category"] for case in cases}:
        raise ValueError("存在没有案例的类别")


def summarize_scenarios(dataset: dict, records: list[dict], mode: str) -> dict:
    if mode not in {"offline", "integration"} or any(row["mode"] != mode for row in records):
        raise ValueError("不能混合离线和真实结果")
    categories = []
    for category in dataset["categories"]:
        selected = [row for row in records if row["category"] == category["id"]]
        expected_count = sum(case["category"] == category["id"] for case in dataset["cases"])
        categories.append({**category, "case_count": expected_count,
                           "passed_cases": sum(row["passed"] for row in selected),
                           "passed": len(selected) == expected_count and all(row["passed"] for row in selected)})
    return {"mode": mode, "total_categories": len(categories),
            "passed_categories": sum(category["passed"] for category in categories),
            "requested_cases": len(dataset["cases"]), "passed_cases": sum(row["passed"] for row in records),
            "categories": categories}


def write_result(path: Path, result: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(result, ensure_ascii=False, indent=2, default=str, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


async def evaluate_scenarios(dataset_path: Path, output: Path, *, mode: str = "offline", executor=run_scenario) -> dict:
    if mode not in {"offline", "integration"}:
        raise ValueError("未知评测模式")
    if await asyncio.to_thread(output.exists):
        raise FileExistsError("评测记录已存在，请使用新文件名")
    raw = await asyncio.to_thread(dataset_path.read_bytes)
    dataset = json.loads(raw)
    validate_scenarios(dataset)
    run_id = "eval_" + uuid4().hex[:12]
    root = Path(__file__).resolve().parents[3]
    evidence_paths = [Path(__file__), root / "src/agents/evaluation/scenario_backend.py",
                      root / "src/agents/evaluation/scenario_fixtures.py",
                      root / "scripts/run_scenario_evaluation.py", root / "data/prescription/dailymed-sample-v1.json"]
    fingerprints = {}
    for path in evidence_paths:
        fingerprints[str(path.relative_to(root))] = hashlib.sha256(await asyncio.to_thread(path.read_bytes)).hexdigest()
    result = {"dataset": dataset["version"], "dataset_sha256": hashlib.sha256(raw).hexdigest(),
              "generated_at": datetime.now(timezone.utc).isoformat(), "mode": mode,
              "code_revision": (await asyncio.to_thread(subprocess.check_output, ["git", "rev-parse", "HEAD"], text=True)).strip(),
              "scope": "固定业务入口的流程覆盖；离线模型/存储均为替身，不衡量Supervisor意图识别或医学正确率",
              "real_service_calls": 0 if mode == "offline" else None,
              "source_sha256": fingerprints,
              "records": [], "run_id": run_id}
    stopped = False
    for case in dataset["cases"]:
        row = {"id": case["id"], "category": case["category"], "mode": mode, "passed": False,
               "inputs": case["inputs"], "expected": case["expected"]}
        if stopped:
            row.update(status="not_run", failures=["此前服务失败，未继续执行"])
        else:
            try:
                actual = await executor(case, mode, run_id)
                failures = check_expected(actual, case["expected"])
                row.update(actual=actual, failures=failures, passed=not failures, status="completed")
                if mode == "integration" and actual.get("service_failed"):
                    stopped = True
            except Exception as error:
                row.update(status="failed", error=type(error).__name__, failures=["执行异常"])
                stopped = mode == "integration"
        result["records"].append(row)
        result["summary"] = summarize_scenarios(dataset, result["records"], mode)
        await asyncio.to_thread(write_result, output, result)
    return result
