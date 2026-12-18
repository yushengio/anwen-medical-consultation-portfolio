"""旧 JWT 工具的兼容入口，统一使用应用签名配置。"""
from src.core.auth import issue_token, verify_token
from src.core.config import get_settings
from src.core.deps import bearer as oauth2_scheme

__all__ = ["encode_jwt", "oauth2_scheme", "verify_jwt"]


def encode_jwt(payload: dict) -> str:
    return issue_token(str(payload["sub"]), get_settings())


def verify_jwt(token: str) -> dict:
    return {"sub": str(verify_token(token, get_settings()))}
