"""受权限约束的同期运营查询入口。"""
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession

from src.agents.context import UserContext
from src.agents.operations import run_query
from src.api.routers.chat import ChatRequest
from src.core.auth import Principal
from src.core.demo_trace import safe_trace, trace_allowed
from src.core.deps import require_roles
from src.core.llm import get_chat_model
from src.infra.database import get_db
from src.infra.redis_cache import get_redis_client

router = APIRouter(prefix="/api/v1/operations", tags=["operations"])
authorized = require_roles("doctor", "operation")


@router.post("/query")
async def query(
    request: ChatRequest,
    user: Principal = Depends(authorized),
    db: AsyncSession = Depends(get_db),
    redis=Depends(get_redis_client),
):
    if request.patient_id is not None or request.user_id not in {None, user.user_id}:
        raise HTTPException(403, "当前账号无权访问该统计会话")
    context = UserContext(user.user_id, request.session_id, role=user.role, department_id=user.department_id)
    result = await run_query(
        request.message, context, get_chat_model("strong"), db, redis,
        trace_enabled=trace_allowed(user.role),
    )
    if "trace" in result:
        result["trace"] = safe_trace(result["trace"])
    return result
