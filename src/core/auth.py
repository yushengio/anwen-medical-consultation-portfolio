"""验证签名与时效，权限每次请求从服务端账号记录加载。"""
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import jwt
from fastapi import HTTPException

from src.core.config import Settings

ROLES = ("patient", "doctor", "pharmacist", "operation")


@dataclass(frozen=True)
class Principal:
    user_id: str
    role: str
    patient_id: int | None = None
    department_id: int | None = None


def _signing_key(settings: Settings) -> str:
    key = settings.AUTH_JWT_SECRET.get_secret_value()
    if len(key.encode("utf-8")) < 32:
        raise HTTPException(503, "登录服务暂不可用")
    return key


def issue_token(user_id: str, settings: Settings) -> str:
    now = datetime.now(timezone.utc)
    return jwt.encode(
        {"sub": user_id, "iat": now, "exp": now + timedelta(minutes=settings.AUTH_TOKEN_MINUTES),
         "iss": settings.APP_NAME, "aud": "tiangong-api"},
        _signing_key(settings),
        algorithm="HS256",
    )


def unauthorized() -> HTTPException:
    return HTTPException(401, "请登录后重试", headers={"WWW-Authenticate": "Bearer"})


def verify_token(token: str, settings: Settings) -> int:
    try:
        payload = jwt.decode(
            token, _signing_key(settings), algorithms=["HS256"], issuer=settings.APP_NAME, audience="tiangong-api",
            options={"require": ["sub", "exp", "iat", "iss", "aud"]},
        )
        account_id = int(payload["sub"])
        if not 0 < account_id <= 2**63 - 1 or payload["sub"] != str(account_id):
            raise ValueError("账号编号无效")
        return account_id
    except (jwt.InvalidTokenError, ValueError, TypeError):
        raise unauthorized() from None
