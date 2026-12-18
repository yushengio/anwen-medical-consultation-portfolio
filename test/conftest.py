import pytest
from fakeredis.aioredis import FakeRedis

from test.fakes import FakeChatModel


@pytest.fixture
def fake_llm():
    """返回用于创建响应队列聊天模型的工厂。"""
    return FakeChatModel


@pytest.fixture
def fake_redis():
    """返回异步内存 Redis 替身。"""
    return FakeRedis()


@pytest.fixture(autouse=True)
def isolated_document_registry(request, monkeypatch, fake_redis):
    """离线测试的版本闸门使用内存 Redis；integration 保持真实依赖。"""
    if request.node.get_closest_marker("integration"):
        return
    from src.agents.knowledge import document_registry
    async def client():
        return fake_redis
    monkeypatch.setattr(document_registry, "get_redis_client", client)
