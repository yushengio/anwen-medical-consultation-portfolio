from langchain_core.messages import AIMessage, HumanMessage

from src.agents.context import UserContext
from src.agents.inquiry.session_store import InquirySessionStore
from src.agents.inquiry.state import InquiryPhase, InquiryState


async def test_session_store_message_round_trip_and_ttl(fake_redis):
    store = InquirySessionStore(fake_redis, ttl=120)
    context = UserContext(user_id="user-1", session_id="session-1")
    state = InquiryState(
        phase=InquiryPhase.SYMPTOM_CONFIRM,
        round=2,
        messages=[HumanMessage(content="我头痛"), AIMessage(content="还有发热吗？")],
    )

    await store.save(context, state)
    loaded = await store.load(context)

    assert loaded is not None
    assert [type(message) for message in loaded.messages] == [HumanMessage, AIMessage]
    assert [message.content for message in loaded.messages] == ["我头痛", "还有发热吗？"]
    assert await fake_redis.ttl(store.key(context)) > 0
    assert await store.is_active(context)


async def test_session_store_clear_and_ttl_refresh(fake_redis):
    store = InquirySessionStore(fake_redis, ttl=120)
    context = UserContext(user_id="user-2", session_id="session-2")
    state = InquiryState(messages=[HumanMessage(content="腹痛")])

    await store.save(context, state)
    await fake_redis.expire(store.key(context), 1)
    await store.save(context, state)
    assert await fake_redis.ttl(store.key(context)) > 1

    await store.clear(context)
    assert not await store.is_active(context)
    assert await store.load(context) is None


async def test_session_store_uses_thread_keys_and_separate_active_marker(fake_redis):
    store = InquirySessionStore(fake_redis, ttl=120)
    first = UserContext(user_id="user-3", session_id="session-a")
    second = UserContext(user_id="user-3", session_id="session-b")
    assert store.thread_id(first) == "user-3:session-a"
    assert store.key(first) == "inquiry:state:user-3:session-a"
    assert store.lock_key(first) == "inquiry:lock:user-3:session-a"
    assert store.active_key(first) == "inquiry_active:user-3:session-a"

    await store.save(first, InquiryState(user_id=first.user_id, session_id=first.session_id))

    assert await store.is_active(first)
    assert not await store.is_active(second)
    assert await fake_redis.ttl(store.active_key(first)) > 0
    await store.clear(first)
    assert not await store.is_active(first)
