import asyncio
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage

from src.agents.context import UserContext
from src.agents.inquiry import service as service_module
from src.agents.inquiry.service import InquiryService
from src.agents.inquiry.session_store import InquirySessionStore
from src.agents.inquiry.state import InquiryPhase, InquiryState


@pytest.mark.parametrize("start", [False, True])
async def test_same_session_only_executes_one_turn_and_preserves_busy_state(fake_redis, monkeypatch, start):
    store = InquirySessionStore(fake_redis)
    ctx = UserContext(user_id="u", session_id="s")
    original = InquiryState(user_id="u", session_id="s", phase=InquiryPhase.CLARIFY, round=2)
    await store.save(ctx, original)
    entered, finish = asyncio.Event(), asyncio.Event()
    inputs = []

    async def run(state, message, deps):
        inputs.append(message)
        entered.set()
        await finish.wait()
        return state.model_copy(update={"phase": InquiryPhase.CLARIFY, "messages": [AIMessage(content="完成")]})

    monkeypatch.setattr(service_module, "run_inquiry_turn", run)
    service = InquiryService(SimpleNamespace(session_store=store))
    first = asyncio.create_task(service.handle_turn(ctx, "第一条"))
    await entered.wait()
    try:
        second = await asyncio.wait_for(service.handle_turn(ctx, "第二条", start=start), timeout=1)
        assert second.reply == "上一条消息还在处理中，请稍后再发送。"
        assert second.state == original
        assert await store.load(ctx) == original
        assert inputs == ["第一条"]
    finally:
        finish.set()
        await first


async def test_exception_releases_session_lock(fake_redis, monkeypatch):
    store = InquirySessionStore(fake_redis)
    ctx = UserContext(user_id="u", session_id="error")

    async def fail(*args):
        raise RuntimeError("模拟节点异常")

    monkeypatch.setattr(service_module, "run_inquiry_turn", fail)
    service = InquiryService(SimpleNamespace(session_store=store))
    with pytest.raises(RuntimeError, match="模拟节点异常"):
        await service.handle_turn(ctx, "头痛", start=True)
    assert not await fake_redis.exists("inquiry:lock:u:error")
    assert await store.acquire_lock(ctx)


@pytest.mark.parametrize("phase", [InquiryPhase.CLARIFY, InquiryPhase.END])
async def test_turn_starts_or_clears_active_marker(fake_redis, monkeypatch, phase):
    store = InquirySessionStore(fake_redis)
    ctx = UserContext(user_id="u", session_id=f"phase-{phase.value}")

    async def run(state, message, deps):
        return state.model_copy(update={"phase": phase, "messages": [AIMessage(content="答复")]})

    monkeypatch.setattr(service_module, "run_inquiry_turn", run)
    service = InquiryService(SimpleNamespace(session_store=store))

    result = await service.handle_turn(ctx, "开始", start=True)

    assert result.phase is phase
    assert await store.is_active(ctx) is (phase is not InquiryPhase.END)
    assert (await store.load(ctx) is None) is (phase is InquiryPhase.END)


async def test_turn_trace_is_returned_but_not_persisted(fake_redis, monkeypatch):
    store = InquirySessionStore(fake_redis)
    ctx = UserContext(user_id="u", session_id="trace")
    trace = {"entry": "first_turn", "nodes": ["load_context", "extract_symptoms"]}

    async def run(state, message, deps):
        return state.model_copy(update={
            "phase": InquiryPhase.CLARIFY,
            "trace": trace,
            "messages": [AIMessage(content="请描述症状")],
        })

    monkeypatch.setattr(service_module, "run_inquiry_turn", run)
    result = await InquiryService(SimpleNamespace(session_store=store)).handle_turn(ctx, "开始", start=True)

    assert result.trace == {**trace, "phase": "CLARIFY", "round": 0, "inquiry_active": True}
    assert (await store.load(ctx)).trace == {}


async def test_expired_lock_reacquired_and_previous_owner_cannot_release(fake_redis):
    store = InquirySessionStore(fake_redis)
    ctx = UserContext(user_id="u", session_id="expiry")
    acquire = getattr(store, "acquire_lock", None)
    assert callable(acquire), "缺少 Redis 会话锁"
    old = await acquire(ctx)
    assert old
    assert 0 < await fake_redis.ttl("inquiry:lock:u:expiry") <= 60
    assert await acquire(ctx) is None
    await fake_redis.pexpire("inquiry:lock:u:expiry", 0)
    new = await acquire(ctx)
    assert new and new != old
    await store.release_lock(ctx, old)
    assert await acquire(ctx) is None
    await store.release_lock(ctx, new)
    assert await acquire(ctx)
