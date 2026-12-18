"""运行场景覆盖矩阵；--integration 调用真实服务，默认离线替身。"""

import argparse
import asyncio
import json
from datetime import datetime
from pathlib import Path

from loguru import logger

from src.agents.evaluation.scenarios import evaluate_scenarios

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "data/eval/scenarios_v1.json")
    parser.add_argument("--integration", action="store_true", help="使用真实服务运行集成回归")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    mode = "integration" if args.integration else "offline"
    output = args.output or ROOT / "output/evaluations" / f"scenarios_{mode}_{datetime.now():%Y%m%d_%H%M%S}.json"
    logger.remove()
    result = asyncio.run(evaluate_scenarios(args.dataset, output, mode=mode))
    print(json.dumps(result["summary"], ensure_ascii=False, indent=2))
    print(f"原始记录：{output}")
    if result["summary"]["passed_cases"] != result["summary"]["requested_cases"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
