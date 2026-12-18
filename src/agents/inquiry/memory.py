"""问诊事实专用命名空间。"""
import asyncio
import hashlib
import re
from collections.abc import Callable
from functools import cached_property
from typing import Protocol

from langgraph.store.base import BaseStore


class HealthMemoryStore(Protocol):
    async def read(self, user_id: str) -> list[str]: ...
    async def write(self, user_id: str, values: list[str]) -> None: ...


def clean_fact(value: str) -> str:
    value = value.strip()
    if not 1 <= len(value) <= 60 or not re.fullmatch(r"[\u3400-\u9fffA-Za-z .（）()·-]+", value):
        return ""
    if any(marker in value for marker in ("可能", "疑似", "手机号", "身份证")):
        return ""
    return value


class MemoryAdapter:
    def __init__(self, factory: Callable[[], BaseStore]):
        self.factory = factory
        self._initializing = asyncio.Lock()

    @cached_property
    def store(self) -> BaseStore:
        return self.factory()

    async def _store(self) -> BaseStore:
        async with self._initializing:
            return await asyncio.to_thread(lambda: self.store)

    async def read(self, user_id: str) -> list[str]:
        namespace = ("inquiry_health", user_id)
        result = await (await self._store()).asearch(namespace, limit=100)
        return [
            fact for item in result if item.namespace == namespace
            if isinstance(item.value.get("fact"), str) and (fact := clean_fact(item.value["fact"]))
        ]

    async def write(self, user_id: str, values: list[str]) -> None:
        store = await self._store()
        for value in values:
            fact = clean_fact(value)
            if fact:
                key = hashlib.sha256(fact.casefold().encode()).hexdigest()
                await store.aput(("inquiry_health", user_id), key, {"fact": fact}, index=False)
