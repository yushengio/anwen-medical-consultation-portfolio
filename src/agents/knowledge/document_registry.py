"""跨集合的文档版本闸门。缺注册、撤权、更新失败均不返回旧证据。"""
import hashlib
import json
from contextlib import asynccontextmanager
from uuid import uuid4

from src.agents.operations import release_lock
from src.infra.redis_cache import get_redis_client


def registry_key(name: str) -> str:
    return "knowledge:versions:v1:" + hashlib.sha256(name.encode()).hexdigest()


class DocumentRegistry:
    def __init__(self, redis):
        self.redis = redis

    async def allowed(self, rows: list[dict]) -> list[dict]:
        if not rows:
            return []
        values = await self.redis.mget([registry_key(row.get("doc_name", "")) for row in rows])
        allowed = []
        for row, raw in zip(rows, values, strict=True):
            try:
                state = json.loads(raw) if raw else {}
            except (ValueError, TypeError):
                state = {}
            if state.get("status") == "active" and row.get("doc_id") and state.get("doc_id") == row["doc_id"]:
                allowed.append(row)
        return allowed

    @asynccontextmanager
    async def update(self, name: str, doc_id: str):
        key, token = registry_key(name), uuid4().hex
        lock = key + ":lock"
        if not await self.redis.set(lock, token, nx=True, ex=600):
            raise RuntimeError("文档正在更新，请稍后重试")
        try:
            await self.redis.set(key, json.dumps({"status":"pending", "doc_id":doc_id}))
            yield
            # WATCH 锁令牌，超长任务失去锁后禁止激活旧版本。
            async with self.redis.pipeline(transaction=True) as pipe:
                await pipe.watch(lock)
                if await pipe.get(lock) not in {token, token.encode()}:
                    raise RuntimeError("文档更新锁已失效")
                pipe.multi()
                pipe.set(key, json.dumps({"status":"active", "doc_id":doc_id}))
                await pipe.execute()
        finally:
            await release_lock(self.redis, lock, token)

    async def revoke(self, name: str):
        # 同一锁串行化撤权和更新；撤权成功后任何保留集合的旧行都不可见。
        key, token = registry_key(name), uuid4().hex
        lock = key + ":lock"
        if not await self.redis.set(lock, token, nx=True, ex=600):
            raise RuntimeError("文档正在更新，请稍后重试")
        try:
            await self.redis.set(key, json.dumps({"status":"revoked"}))
        finally:
            await release_lock(self.redis, lock, token)


async def get_registry() -> DocumentRegistry:
    return DocumentRegistry(await get_redis_client())
