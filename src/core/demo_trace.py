"""演示 trace 的开关、角色门控和敏感信息清理。"""
import re
from typing import Any

from src.core.config import get_settings

_PHONE = re.compile(r"(?<!\d)1[3-9]\d(?:[- ]?\d){8}(?!\d)")
_ID_CARD = re.compile(r"(?<!\d)(?:\d{15}|\d{17}[\dXx])(?!\d)")
_SECRET = re.compile(r"\bsk-[A-Za-z0-9_-]{8,}\b", re.IGNORECASE)
_SENSITIVE_KEYS = {
    "phone", "phonenumber", "patientphone", "phoneno", "mobile", "mobilenumber",
    "mobilephone", "patientmobile", "telephone", "tel", "idcard", "idcardno",
    "idcardnumber", "patientidcard", "patientid", "password", "secret", "secretkey",
    "apikey", "apisecret", "authorization", "authorizationheader", "accesstoken",
    "bearertoken", "token",
}


def trace_allowed(role: str) -> bool:
    return get_settings().DEMO_TRACE_ENABLED and role in {"doctor", "operation"}


def safe_trace(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            str(key): safe_trace(item)
            for key, item in value.items()
            if re.sub(r"[^a-z0-9]", "", str(key).casefold()) not in _SENSITIVE_KEYS
        }
    if isinstance(value, list | tuple):
        return [safe_trace(item) for item in value[:100]]
    if isinstance(value, str):
        text = _PHONE.sub("[已脱敏]", value)
        text = _ID_CARD.sub("[已脱敏]", text)
        return _SECRET.sub("[已脱敏]", text)[:4000]
    if value is None or isinstance(value, int | float | bool):
        return value
    return safe_trace(str(value))
