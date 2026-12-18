from types import SimpleNamespace

import pytest

from src.agents.workers import knowledge_agent, operation_agent


@pytest.mark.parametrize("module", [knowledge_agent, operation_agent])
def test_query_generation_tools_receive_strong_model(module, monkeypatch):
    monkeypatch.setattr(module, "get_chat_model", lambda tier, **kwargs: SimpleNamespace(tier=tier))
    monkeypatch.setattr(module, "get_embeddings", lambda: object())
    monkeypatch.setattr(module, "get_neo4j_driver", lambda: object())
    monkeypatch.setattr(module, "get_milvus_client_alias", lambda: None)
    monkeypatch.setattr(module, "MilvusClient", lambda **kwargs: object())
    monkeypatch.setattr(module, "build_knowledge_tools", lambda deps: [SimpleNamespace(name="search_knowledge_sql", model=deps.llm)])
    monkeypatch.setattr(module, "create_agent", lambda **kwargs: kwargs)
    factory = module.create_knowledge_agent if module is knowledge_agent else module.create_operation_agent
    agent = factory()
    assert agent["tools"][0].model.tier == "strong"
    assert agent["model"].tier == ("fast" if module is knowledge_agent else "strong")
