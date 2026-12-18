"""账号登录。账号由服务端维护。"""
import asyncio

from fastapi import APIRouter, Depends, Response
from pydantic import BaseModel, ConfigDict, Field, SecretStr
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from src.core.account import Account
from src.core.auth import ROLES, Principal, issue_token, unauthorized
from src.core.config import Settings, get_settings
from src.core.demo_trace import trace_allowed
from src.core.deps import get_current_user
from src.infra.database import get_db
from src.utils.password_utils import verify_password

router = APIRouter(prefix="/api/v1/auth", tags=["auth"])
# 固定的无效账号校验散列，使不存在时也执行 bcrypt。
DUMMY_HASH = "$2b$12$LQv3c1yqBWVHxkd0LHAkCOYz6TtxD6lHlXxPUMCZGCsyI5/Sr.WyK"


@router.get("/me")
async def current_identity(user: Principal = Depends(get_current_user)):
    return {
        "user_id": user.user_id,
        "role": user.role,
        "department_id": user.department_id,
        "demo_trace_enabled": trace_allowed(user.role),
    }


class Login(BaseModel):
    model_config = ConfigDict(extra="forbid")

    username: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_.-]+$")
    password: SecretStr


@router.post("/login")
async def login(
    request: Login,
    response: Response,
    settings: Settings = Depends(get_settings),
    db: AsyncSession = Depends(get_db),
):
    password = request.password.get_secret_value()
    if not 1 <= len(password.encode("utf-8")) <= 72:
        raise unauthorized()
    account = await db.scalar(select(Account).where(Account.username == request.username))
    try:
        verified = await asyncio.to_thread(verify_password, password, account.password_hash if account else DUMMY_HASH)
    except ValueError:
        verified = False
    if not verified or account is None or not account.active or account.role not in ROLES:
        raise unauthorized()
    response.headers["Cache-Control"] = "no-store"
    return {"access_token": issue_token(str(account.id), settings), "token_type": "bearer"}
