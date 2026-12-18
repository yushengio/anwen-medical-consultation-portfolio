"""终端直接运行智慧问诊，不经过 Supervisor。"""

from __future__ import annotations

import argparse
import asyncio
import uuid

from src.agents.context import UserContext
from src.agents.inquiry.service import get_inquiry_service


async def run_demo(patient_id: int | None = None) -> None:
    service = get_inquiry_service()
    context = UserContext(
        user_id="demo-user",
        session_id=f"demo-{uuid.uuid4().hex[:12]}",
        patient_id=patient_id,
    )
    print("天宫医疗智慧问诊演示（输入‘不问了’可结束）")
    try:
        message = input("患者：").strip()
    except EOFError:
        return
    start = True
    while message:
        result = await service.handle_turn(context, message, start=start)
        start = False
        print(f"系统：{result.reply}")
        print(f"[phase={result.phase.value} round={result.round}]")
        print(f"[已确认症状：{'、'.join(result.state.confirmed_symptoms) or '无'}]")
        candidates = result.state.candidate_diseases[:3]
        print(
            "[候选："
            + ("；".join(f"{item.name}({item.confidence:.2f})" for item in candidates) or "无")
            + "]"
        )
        if result.finished:
            break
        try:
            message = input("患者：").strip()
        except EOFError:
            print("演示输入结束。")
            break


def main() -> None:
    parser = argparse.ArgumentParser(description="终端智慧问诊演示")
    parser.add_argument("--patient-id", type=int, help="演示患者档案 ID")
    args = parser.parse_args()
    asyncio.run(run_demo(args.patient_id))


if __name__ == "__main__":
    main()
