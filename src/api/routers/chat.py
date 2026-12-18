from __future__ import annotations

import asyncio
import json
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from langchain_core.messages import BaseMessage
from loguru import logger
from openai import APITimeoutError
from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.agents.context import UserContext
from src.agents.inquiry.messages import DISCLAIMER, EMERGENCY_MESSAGE
from src.agents.inquiry.rules import find_emergency_keyword
from src.agents.inquiry.service import InquiryService, InquiryTurnResult
from src.agents.inquiry.service import get_inquiry_service as _get_inquiry_service
from src.agents.inquiry.state import InquiryPhase, InquiryState
from src.agents.supervisor_agent import get_supervisor_agent as _get_supervisor_agent
from src.core.auth import Principal
from src.core.config import get_settings
from src.core.demo_trace import safe_trace, trace_allowed
from src.core.deps import get_current_user
from src.core.traffic import bounded, consume
from src.infra.redis_cache import get_redis_client

router = APIRouter(prefix="/api/v1/chat", tags=["chat"])
TIMEOUT_REPLY = "本次处理超时，请稍后重试。症状持续或加重时请及时就医。\n\n" + DISCLAIMER
GENERAL_ERROR = "服务暂时不可用，请稍后再试"
RATE_ERROR = "请求过于频繁，请稍后再试"


async def get_rate_check(redis=Depends(get_redis_client)):
    async def check(user_id: str) -> None:
        try:
            allowed = await bounded(consume(redis, user_id, get_settings().CHAT_REQUESTS_PER_MINUTE), 2)
        except Exception as error:
            logger.warning("限流服务失败 | type={}", type(error).__name__)
            raise HTTPException(503, GENERAL_ERROR) from None
        if not allowed:
            raise HTTPException(429, RATE_ERROR)
    return check



class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    user_id: str | None = Field(default=None, min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")
    session_id: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")
    message: str = Field(min_length=1, max_length=2000)
    patient_id: int | None = None
    demo_inquiry: bool = False

    @field_validator("message")
    @classmethod
    def message_must_not_be_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("message 不能为空")
        return value


class InquiryResponse(BaseModel):
    phase: str
    round: int
    max_rounds: int
    confirmed_symptoms: list[str]
    finished: bool
    debug: dict[str, Any] | None = None


class ChatResponse(BaseModel):
    reply: str
    session_id: str
    mode: Literal["inquiry", "supervisor"]
    inquiry: InquiryResponse | None = None
    error: Literal["timeout"] | None = None
    trace: dict[str, Any] | None = None


class LazyInquiryService:
    """延迟连接问诊依赖，使急症提示能在依赖失败时返回。"""

    async def is_active(self, context: UserContext) -> bool:
        service = await asyncio.to_thread(_get_inquiry_service)
        return await service.is_active(context)

    async def handle_turn(self, context: UserContext, message: str, *, start: bool = False) -> InquiryTurnResult:
        service = await asyncio.to_thread(_get_inquiry_service)
        return await service.handle_turn(context, message, start=start)

    async def get_state(self, context: UserContext) -> InquiryState | None:
        service = await asyncio.to_thread(_get_inquiry_service)
        return await service.get_state(context)


def get_inquiry_service() -> LazyInquiryService:
    return LazyInquiryService()


async def get_supervisor_agent_factory():
    """延迟取得 Supervisor，活跃问诊不会初始化该 Agent。"""
    return _get_supervisor_agent


def _context(req: ChatRequest, user: Principal) -> UserContext:
    if req.user_id is not None and req.user_id != user.user_id:
        raise HTTPException(403, "当前账号无权访问该用户会话")
    if req.patient_id is not None and req.patient_id != user.patient_id:
        raise HTTPException(403, "当前账号无权访问该患者档案")
    return UserContext(user.user_id, req.session_id, user.patient_id, user.role, user.department_id)


def _phase_value(phase: InquiryPhase | str) -> str:
    return phase.value if isinstance(phase, InquiryPhase) else str(phase)


def _inquiry_info(
    state: InquiryState,
    *,
    finished: bool,
    debug: bool,
) -> dict[str, Any]:
    details: dict[str, Any] = {
        "phase": _phase_value(state.phase),
        "round": state.round,
        "max_rounds": get_settings().INQUIRY_MAX_ROUNDS,
        "confirmed_symptoms": state.confirmed_symptoms,
        "finished": finished,
    }
    if debug:
        details["debug"] = {
            "candidates": [
                {"name": candidate.name, "confidence": candidate.confidence, "department": candidate.department}
                for candidate in state.candidate_diseases[:5]
            ]
        }
    return details


def _response_for_turn(turn: InquiryTurnResult, session_id: str, *, debug: bool, role: str = "patient") -> ChatResponse:
    response: dict[str, Any] = {}
    if trace_allowed(role) and turn.trace:
        response["trace"] = safe_trace(turn.trace)
    return ChatResponse(
        reply=turn.reply,
        session_id=session_id,
        mode="inquiry",
        inquiry=InquiryResponse.model_validate(
            _inquiry_info(turn.state, finished=turn.finished, debug=debug)
        ),
        **response,
    )


async def _invoke_supervisor(agent, req: ChatRequest, ctx: UserContext):
    config = {"configurable": {"thread_id": f"{ctx.user_id}:{ctx.session_id}"}}
    return await agent.ainvoke(
        {"messages": [{"role": "user", "content": req.message}]},
        config=config,
        context=ctx,
    )


@router.post("", response_model=ChatResponse, response_model_exclude_unset=True)
async def chat(
    req: ChatRequest,
    user: Principal = Depends(get_current_user),
    inquiry_service: InquiryService | LazyInquiryService = Depends(get_inquiry_service),
    supervisor_agent_factory=Depends(get_supervisor_agent_factory),
    rate_check=Depends(get_rate_check),
):
    ctx = _context(req, user)
    urgent = bool(find_emergency_keyword(req.message))
    if not urgent:
        await rate_check(ctx.user_id)
    try:
        if req.demo_inquiry:
            if not trace_allowed(ctx.role):
                raise HTTPException(403, "问诊过程 trace 仅对已启用的医生/运营账号开放")
            active = await inquiry_service.is_active(ctx)
            turn = await bounded(
                inquiry_service.handle_turn(ctx, req.message, start=not active),
                get_settings().LLM_TIMEOUT_SECONDS,
            )
            return _response_for_turn(turn, req.session_id, debug=False, role=ctx.role)
        if urgent:
            return await _urgent_reply(req, ctx, inquiry_service)
        debug = get_settings().APP_DEBUG
        if ctx.role == "patient" and await inquiry_service.is_active(ctx):
            turn = await bounded(inquiry_service.handle_turn(ctx, req.message), get_settings().LLM_TIMEOUT_SECONDS)
            return _response_for_turn(turn, req.session_id, debug=debug, role=ctx.role)

        supervisor_agent = await supervisor_agent_factory()
        result = await bounded(_invoke_supervisor(supervisor_agent, req, ctx), get_settings().LLM_TIMEOUT_SECONDS)
        reply = str(result["messages"][-1].content)
        if ctx.role == "patient" and await inquiry_service.is_active(ctx):
            state = await inquiry_service.get_state(ctx)
            if state:
                return ChatResponse(
                    reply=reply,
                    session_id=req.session_id,
                    mode="inquiry",
                    inquiry=InquiryResponse.model_validate(
                        _inquiry_info(state, finished=False, debug=debug)
                    ),
                )
        return ChatResponse(reply=reply, session_id=req.session_id, mode="supervisor", inquiry=None)
    except (TimeoutError, APITimeoutError):
        return ChatResponse(reply=TIMEOUT_REPLY, session_id=req.session_id, mode="supervisor", error="timeout")
    except HTTPException:
        raise
    except Exception as exc:
        logger.error("聊天接口失败 | type={}", type(exc).__name__)
        raise HTTPException(status_code=500, detail="服务暂时不可用，请稍后再试") from exc


async def _urgent_reply(req: ChatRequest, ctx: UserContext, service: InquiryService | LazyInquiryService) -> ChatResponse:
    if ctx.role == "patient":
        try:
            async with asyncio.timeout(2):
                turn = await service.handle_turn(ctx, req.message)
            if turn.reply == EMERGENCY_MESSAGE:
                return _response_for_turn(turn, req.session_id, debug=False, role=ctx.role)
        except Exception as error:
            logger.warning("急症记录失败 | type={}", type(error).__name__)
    return ChatResponse(reply=EMERGENCY_MESSAGE, session_id=req.session_id, mode="inquiry")


def _event(payload: dict[str, Any]) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


@router.post("/stream")
async def chat_stream(
    req: ChatRequest,
    user: Principal = Depends(get_current_user),
    inquiry_service: InquiryService | LazyInquiryService = Depends(get_inquiry_service),
    supervisor_agent_factory=Depends(get_supervisor_agent_factory),
    rate_check=Depends(get_rate_check),
):
    ctx = _context(req, user)

    urgent = bool(find_emergency_keyword(req.message))

    async def event_generator():
        debug = get_settings().APP_DEBUG
        trace = None
        try:
            if not urgent:
                await rate_check(ctx.user_id)
            if req.demo_inquiry:
                if not trace_allowed(ctx.role):
                    raise HTTPException(403, "问诊过程 trace 仅对已启用的医生/运营账号开放")
                active = await inquiry_service.is_active(ctx)
                turn = await bounded(
                    inquiry_service.handle_turn(ctx, req.message, start=not active),
                    get_settings().LLM_TIMEOUT_SECONDS,
                )
                yield _event({"type": "token", "content": turn.reply})
                mode = "inquiry"
                inquiry = _inquiry_info(turn.state, finished=turn.finished, debug=False)
                trace = safe_trace(turn.trace) if turn.trace else None
            elif urgent:
                response = await _urgent_reply(req, ctx, inquiry_service)
                yield _event({"type": "token", "content": response.reply})
                mode = response.mode
                inquiry = response.inquiry.model_dump(exclude_unset=True) if response.inquiry else None
            elif ctx.role == "patient" and await inquiry_service.is_active(ctx):
                turn = await bounded(inquiry_service.handle_turn(ctx, req.message), get_settings().LLM_TIMEOUT_SECONDS)
                yield _event({"type": "token", "content": turn.reply})
                mode = "inquiry"
                inquiry = _inquiry_info(turn.state, finished=turn.finished, debug=debug)
                if trace_allowed(ctx.role) and turn.trace:
                    trace = safe_trace(turn.trace)
            else:
                config = {"configurable": {"thread_id": f"{ctx.user_id}:{ctx.session_id}"}}
                supervisor_agent = await supervisor_agent_factory()
                pending = []
                # 成功后再发送，超时时避免先发一段未经完整处理的医疗文案。
                async with asyncio.timeout(get_settings().LLM_TIMEOUT_SECONDS):
                    async for chunk in supervisor_agent.astream(
                        {"messages": [{"role": "user", "content": req.message}]},
                        config=config,
                        context=ctx,
                        stream_mode="messages",
                    ):
                        message: BaseMessage | None = chunk[0] if isinstance(chunk, tuple) else chunk
                        content = getattr(message, "content", None)
                        if content:
                            pending.append(content)
                for content in pending:
                    yield _event({"type": "token", "content": content})
                if ctx.role == "patient" and await inquiry_service.is_active(ctx):
                    state = await inquiry_service.get_state(ctx)
                    mode = "inquiry"
                    inquiry = _inquiry_info(state, finished=False, debug=debug) if state else None
                else:
                    mode = "supervisor"
                    inquiry = None
            done: dict[str, Any] = {
                "type": "done",
                "session_id": req.session_id,
                "mode": mode,
                "inquiry": inquiry,
            }
            if trace is not None:
                done["trace"] = trace
            yield _event(done)
        except (TimeoutError, APITimeoutError):
            yield _event({"type": "error", "code": "timeout", "message": TIMEOUT_REPLY})
            yield _event({"type": "done", "session_id": req.session_id, "error": "timeout"})
        except HTTPException as error:
            code = "rate_limited" if error.status_code == 429 else "unavailable"
            yield _event({"type": "error", "code": code, "message": error.detail})
            yield _event({"type": "done", "session_id": req.session_id, "error": code})
        except Exception as exc:
            logger.error("聊天流接口失败 | type={}", type(exc).__name__)
            yield _event({"type": "error", "code": "internal", "message": GENERAL_ERROR})
            yield _event({"type": "done", "session_id": req.session_id, "error": "internal"})


    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
