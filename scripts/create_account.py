"""从受信任的本地运维终端创建账号。"""
import argparse
import asyncio
import re
from getpass import getpass

from sqlalchemy.exc import IntegrityError

from src.core.account import Account
from src.core.auth import ROLES
from src.infra.database import AsyncSessionLocal
from src.utils.password_utils import hash_password


async def create(args, password: str) -> None:
    hashed = await asyncio.to_thread(hash_password, password)
    async with AsyncSessionLocal.begin() as db:
        db.add(Account(
            username=args.username, password_hash=hashed, role=args.role,
            patient_id=args.patient_id, department_id=args.department_id,
        ))


def main() -> None:
    parser = argparse.ArgumentParser(description="创建天宫医疗登录账号")
    parser.add_argument("username")
    parser.add_argument("role", choices=ROLES)
    parser.add_argument("--patient-id", type=int)
    parser.add_argument("--department-id", type=int)
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", args.username):
        parser.error("账号格式无效")
    if args.patient_id is not None and (args.role != "patient" or args.patient_id <= 0):
        parser.error("患者绑定只允许患者角色，且编号必须为正数")
    if args.role == "doctor" and (args.department_id is None or args.department_id <= 0):
        parser.error("医生账号必须绑定有效科室")
    if args.department_id is not None and args.role != "doctor":
        parser.error("科室绑定只允许医生角色")
    password = getpass("密码（至少 12 字符）: ")
    if len(password) < 12 or len(password.encode("utf-8")) > 72:
        parser.error("密码至少 12 字符且不超过 72 字节")
    if password != getpass("再次输入密码: "):
        parser.error("两次密码不一致")
    try:
        asyncio.run(create(args, password))
    except IntegrityError:
        parser.error("账号或患者绑定已存在，或绑定编号无效")


if __name__ == "__main__":
    main()
