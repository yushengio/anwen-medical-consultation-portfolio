import asyncio

import pytest

from src.agents.context import UserContext
from src.agents.inquiry.rules import find_emergency_keyword
from src.core import traffic
from src.core.config import Settings


class FakeLuaRedis:
    def __init__(self):
        self.values = {}
        self.calls = []
        self.lock = asyncio.Lock()

    async def eval(self, script, key_count, key, limit, current):
        self.calls.append((script, key_count, key, limit, current))
        async with self.lock:
            tokens, updated = self.values.get(key, (float(limit), float(current)))
            tokens = min(float(limit), tokens + max(0, float(current) - updated) * float(limit) / 60)
            if tokens < 1:
                return 0
            self.values[key] = (tokens - 1, max(updated, float(current)))
            return 1


def test_rate_and_summary_settings_defaults():
    settings = Settings(_env_file=None)
    assert settings.CHAT_REQUESTS_PER_MINUTE == 20
    assert settings.SUMMARIZATION_TRIGGER_TOKENS == 4000
    assert settings.SUMMARIZATION_TRIGGER_MESSAGES == 12
    assert settings.SUMMARIZATION_KEEP_MESSAGES == 12


@pytest.mark.asyncio
async def test_lua_token_bucket_allows_denies_and_refills(monkeypatch):
    tick = 1000.0
    redis = FakeLuaRedis()
    monkeypatch.setattr(traffic, "now", lambda: tick)
    assert await traffic.consume(redis, "7", 2)
    assert await traffic.consume(redis, "7", 2)
    assert not await traffic.consume(redis, "7", 2)
    tick += 30
    assert await traffic.consume(redis, "7", 2)
    assert len(redis.calls) == 4
    assert all(call[1:4] == (1, "chat:rate:v1:7", 2) for call in redis.calls)
    assert "HMGET" in redis.calls[0][0]
    assert "HSET" in redis.calls[0][0]


@pytest.mark.asyncio
async def test_timeout_cancels_before_side_effect():
    released = asyncio.Event()

    async def slow():
        try:
            await asyncio.sleep(100)
        finally:
            released.set()

    with pytest.raises(TimeoutError):
        await traffic.bounded(slow(), 0.01)
    assert released.is_set()


def test_emergency_is_recognized_without_model():
    assert find_emergency_keyword("呼吸困难")
    assert UserContext("7", "session").role == "patient"
