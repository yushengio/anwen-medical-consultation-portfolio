from fastapi import Depends, HTTPException
from fastapi.params import Query
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.ext.asyncio import AsyncSession

from src.core.account import Account
from src.core.auth import ROLES, Principal, unauthorized, verify_token
from src.core.config import Settings, get_settings
from src.infra.database import get_db

bearer = HTTPBearer(auto_error=False)


async def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer),
    db: AsyncSession = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> Principal:
    if credentials is None:
        raise unauthorized()
    account = await db.get(Account, verify_token(credentials.credentials, settings))
    if account is None or not account.active or account.role not in ROLES:
        raise unauthorized()
    return Principal(str(account.id), account.role, account.patient_id, account.department_id)


def require_roles(*roles: str):
    async def check(user: Principal = Depends(get_current_user)) -> Principal:
        if user.role not in roles:
            raise HTTPException(403, "当前账号无此操作权限")
        return user

    return check


class PageParams:
    """通用分页参数，通过 Depends 注入到接口中"""
    def __init__(
        self,
        page: int = Query(1, ge=1, description="页码，从1开始"),
        page_size: int = Query(10, ge=1, le=100, description="每页条数"),
        keyword: str | None = Query(None, description="搜索关键词"),
    ):
        self.page = page
        self.page_size = page_size
        self.keyword = keyword

    # 动态计算 offset 值，用于 SQL 查询中的 LIMIT 子句
    @property
    def offset(self) -> int:
        """计算 SQL OFFSET"""
        return (self.page - 1) * self.page_size