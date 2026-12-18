"""Redis 用户令牌桶和可取消的异步调用期限。"""
import asyncio
import time
from collections.abc import Awaitable
from typing import TypeVar

T = TypeVar("T")
now = time.time

_CONSUME_TOKEN = """
local values = redis.call('HMGET', KEYS[1], 'tokens', 'updated')
local limit = tonumber(ARGV[1])
local current = tonumber(ARGV[2])
local tokens = tonumber(values[1]) or limit
local updated = tonumber(values[2]) or current
tokens = math.min(limit, tokens + math.max(0, current - updated) * limit / 60)
if tokens < 1 then
    return 0
end
redis.call('HSET', KEYS[1], 'tokens', tokens - 1, 'updated', math.max(updated, current))
redis.call('EXPIRE', KEYS[1], 120)
return 1
"""


async def bounded(job: Awaitable[T], seconds: float) -> T:
    async with asyncio.timeout(seconds):
        return await job


async def consume(redis, user_id: str, limit: int) -> bool:
    key = f"chat:rate:v1:{user_id}"
    allowed = await redis.eval(_CONSUME_TOKEN, 1, key, limit, now())
    return bool(allowed)
