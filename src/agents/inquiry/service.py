from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from functools import lru_cache

from langchain_core.messages import AIMessage
from loguru import logger

from src.agents.context import UserContext
from src.agents.inquiry.deps import InquiryDeps, get_inquiry_deps
from src.agents.inquiry.graph import run_inquiry_turn
from src.agents.inquiry.memory import clean_fact
from src.agents.inquiry.rules import find_emergency_keyword, split_long_term_memory
from src.agents.inquiry.state import InquiryPhase, InquiryState, PatientContext


@dataclass
class InquiryTurnResult:
    reply: str
    phase: InquiryPhase
    round: int
    finished: bool
    state: InquiryState
    trace: dict = field(default_factory=dict)


class InquiryService:
    def __init__(self, deps: InquiryDeps):
        self.deps = deps
        self.store = deps.session_store
        self.memory_store = getattr(deps, "memory_store", None)

    async def is_active(self, ctx: UserContext) -> bool:
        return await self.store.is_active(ctx)

    async def get_state(self, ctx: UserContext) -> InquiryState | None:
        return await self.store.load(ctx)

    async def handle_turn(
        self, ctx: UserContext, message: str, *, start: bool = False
    ) -> InquiryTurnResult:
        token = await self.store.acquire_lock(ctx)
        if token is None:
            state = await self.store.load(ctx)
            if state is None:
                state = InquiryState(user_id=ctx.user_id, session_id=ctx.session_id,
                                     patient_context=PatientContext(patient_id=ctx.patient_id))
            return InquiryTurnResult(
                "上一条消息还在处理中，请稍后再发送。", state.phase, state.round,
                state.phase is InquiryPhase.END, state,
                {"entry": "busy", "nodes": [], "inquiry_active": await self.store.is_active(ctx)},
            )
        try:
            return await self._handle_locked_turn(ctx, message, start=start)
        finally:
            await self.store.release_lock(ctx, token)

    async def _load_memories(self, user_id: str) -> list[str]:
        if self.memory_store is None:
            return []
        try:
            async with asyncio.timeout(1):
                values = await self.memory_store.read(user_id)
        except Exception as error:
            logger.warning("问诊记忆读取失败 | type={}", type(error).__name__)
            return []
        return list(dict.fromkeys(value for value in values if isinstance(value, str) and value.strip()))[:20]

    async def _save_memories(self, user_id: str, state: InquiryState) -> None:
        if self.memory_store is None:
            return
        values = [
            *[f"{value}过敏" for value in state.patient_context.allergy_history],
            *state.patient_context.medical_history,
        ]
        facts = list(dict.fromkeys(fact for value in values if (fact := clean_fact(value))))
        if not facts:
            return
        try:
            async with asyncio.timeout(1):
                existing = await self.memory_store.read(user_id)
                additions = [fact for fact in facts if fact not in existing]
                if additions:
                    await self.memory_store.write(user_id, additions)
        except Exception as error:
            logger.warning("问诊记忆写入失败 | type={}", type(error).__name__)

    async def _handle_locked_turn(
        self, ctx: UserContext, message: str, *, start: bool = False
    ) -> InquiryTurnResult:
        message, _ = split_long_term_memory(message)
        urgent = bool(find_emergency_keyword(message))
        if start:
            await self.store.clear(ctx)
        state = None if start else await self.store.load(ctx)
        if state is None:
            memories = [] if urgent else await self._load_memories(ctx.user_id)
            state = InquiryState(
                user_id=ctx.user_id, session_id=ctx.session_id,
                patient_context=PatientContext(patient_id=ctx.patient_id, long_term_memories=memories),
            )
        new_state = await run_inquiry_turn(state, message, self.deps)
        trace = dict(new_state.trace)
        trace["phase"] = new_state.phase.value
        trace["round"] = new_state.round
        finished = new_state.phase is InquiryPhase.END
        if finished:
            await self.store.clear(ctx)
            trace["inquiry_active"] = False
            if not urgent and (new_state.result is None or new_state.result.urgency_level != "emergency"):
                await self._save_memories(ctx.user_id, new_state)
        else:
            await self.store.save(ctx, new_state.model_copy(update={"trace": {}}))
            trace["inquiry_active"] = await self.store.is_active(ctx)
        reply = next(
            (str(item.content) for item in reversed(new_state.messages) if isinstance(item, AIMessage)),
            "",
        )
        return InquiryTurnResult(reply, new_state.phase, new_state.round, finished, new_state, trace)


@lru_cache(maxsize=1)
def get_inquiry_service() -> InquiryService:
    return InquiryService(get_inquiry_deps())
