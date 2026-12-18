from __future__ import annotations

import json
from typing import Any
from uuid import uuid4

from langchain_core.messages import messages_from_dict, messages_to_dict
from redis.asyncio import Redis
from redis.exceptions import WatchError

from src.agents.context import UserContext
from src.agents.inquiry.state import InquiryState
from src.core.config import get_settings


class InquirySessionStore:
    def __init__(self, redis: Redis, ttl: int | None = None):
        self.redis = redis
        self.ttl = ttl or get_settings().INQUIRY_SESSION_TTL

    @staticmethod
    def thread_id(ctx: UserContext) -> str:
        return f"{ctx.user_id}:{ctx.session_id}"

    @classmethod
    def key(cls, ctx: UserContext) -> str:
        return f"inquiry:state:{cls.thread_id(ctx)}"

    @classmethod
    def active_key(cls, ctx: UserContext) -> str:
        return f"inquiry_active:{cls.thread_id(ctx)}"

    async def load(self, ctx: UserContext) -> InquiryState | None:
        raw = await self.redis.get(self.key(ctx))
        if raw is None:
            return None
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8")
        payload = json.loads(raw)
        payload["messages"] = messages_from_dict(payload.get("messages", []))
        return InquiryState.model_validate(payload)

    async def save(self, ctx: UserContext, state: InquiryState) -> None:
        payload: dict[str, Any] = state.model_dump(mode="json")
        payload["messages"] = messages_to_dict(state.messages)
        await self.redis.set(self.key(ctx), json.dumps(payload, ensure_ascii=False), ex=self.ttl)
        await self.redis.set(self.active_key(ctx), "1", ex=self.ttl)

    async def clear(self, ctx: UserContext) -> None:
        await self.redis.delete(self.key(ctx), self.active_key(ctx))

    async def is_active(self, ctx: UserContext) -> bool:
        return bool(await self.redis.exists(self.active_key(ctx)))

    @classmethod
    def lock_key(cls, ctx: UserContext) -> str:
        return f"inquiry:lock:{cls.thread_id(ctx)}"

    async def acquire_lock(self, ctx: UserContext) -> str | None:
        token = uuid4().hex
        acquired = await self.redis.set(self.lock_key(ctx), token, nx=True, ex=60)
        return token if acquired else None

    async def release_lock(self, ctx: UserContext, token: str) -> None:
        key = self.lock_key(ctx)
        # WATCH 保证比较 token 和删除之间没有别的持有者替换锁。
        async with self.redis.pipeline(transaction=True) as pipe:
            while True:
                try:
                    await pipe.watch(key)
                    value = await pipe.get(key)
                    if isinstance(value, bytes):
                        value = value.decode("utf-8")
                    if value != token:
                        await pipe.unwatch()
                        return
                    pipe.multi()
                    pipe.delete(key)
                    await pipe.execute()
                    return
                except WatchError:
                    continue
