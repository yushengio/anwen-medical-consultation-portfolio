from types import SimpleNamespace

import pytest

from src.core import llm
from src.core.config import Settings


@pytest.mark.asyncio
async def test_local_factory_uses_cpu_model_without_remote_key(monkeypatch, tmp_path):
    class Model:
        def __init__(self, **kwargs):
            assert kwargs["specific_model_path"] == str(tmp_path)
            assert kwargs["model_name"] == "BAAI/bge-small-zh-v1.5"
        def passage_embed(self, texts, **kwargs):
            return [SimpleNamespace(tolist=lambda: [0.2] * 512) for _ in texts]
        def query_embed(self, text, **kwargs):
            return [SimpleNamespace(tolist=lambda: [0.4] * 512)]
    import fastembed
    monkeypatch.setattr(fastembed, "TextEmbedding", Model)
    settings = Settings(EMBEDDING_PROVIDER="local", LOCAL_EMBEDDING_PATH=str(tmp_path), DASHSCOPE_API_KEY="")
    monkeypatch.setattr(llm, "get_settings", lambda: settings)
    embeddings = llm.get_embeddings()
    assert len(await embeddings.aembed_query("测试")) == 512
    assert len(await embeddings.aembed_documents(["A", "B"])) == 2


def test_local_embedding_spaces_use_separate_collections():
    remote = Settings(EMBEDDING_PROVIDER="dashscope")
    local = Settings(EMBEDDING_PROVIDER="local")
    assert local.embedding_dimensions == 512 and remote.embedding_dimensions == 1024
    assert local.knowledge_collection != remote.knowledge_collection
    assert local.symptom_collection != remote.symptom_collection
    assert local.memory_collection != remote.memory_collection
