from functools import lru_cache
from typing import Literal

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_deepseek import ChatDeepSeek
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from src.core.config import ConfigError, get_settings
from src.core.local_embeddings import LocalEmbeddings


@lru_cache(maxsize=None)
def _create_chat_model(
    tier: Literal["fast", "strong"], temperature: float, provider: str,
    api_key: str, dashscope_base_url: str, dashscope_flash: str,
    dashscope_strong: str, deepseek_flash: str, deepseek_strong: str, timeout: float,
) -> BaseChatModel:
    """按统一配置构造并缓存聊天模型。"""
    if provider == "dashscope":
        if not api_key:
            raise ConfigError("缺少环境变量 DASHSCOPE_API_KEY")
        model = dashscope_flash if tier == "fast" else dashscope_strong
        return ChatOpenAI(
            model=model,
            api_key=api_key,
            base_url=dashscope_base_url,
            temperature=temperature,
            timeout=timeout,
            max_retries=0,
        )

    if not api_key:
        raise ConfigError("缺少环境变量 DEEPSEEK_API_KEY")
    model = deepseek_flash if tier == "fast" else deepseek_strong
    return ChatDeepSeek(
        model=model,
        api_key=api_key,
        temperature=temperature,
        timeout=timeout,
        max_retries=0,
        extra_body={"thinking": {"type": "disabled"}},
    )


@lru_cache(maxsize=8)
def _create_embeddings(api_key: str, model: str, base_url: str, dimensions: int, timeout: float) -> Embeddings:
    if not api_key:
        raise ConfigError("缺少环境变量 DASHSCOPE_API_KEY")
    return OpenAIEmbeddings(
        model=model, api_key=api_key, base_url=base_url, dimensions=dimensions,
        chunk_size=20 if model.startswith("qwen3.7") else 10,
        check_embedding_ctx_length=False, model_kwargs={"encoding_format": "float"}, max_retries=0, request_timeout=timeout,
    )


def get_chat_model(
    tier: Literal["fast", "strong"] = "fast", temperature: float = 0.3
) -> BaseChatModel:
    """按配置获取聊天模型，同配置与参数共享缓存实例。"""
    settings = get_settings()
    key = settings.DASHSCOPE_API_KEY if settings.LLM_PROVIDER == "dashscope" else settings.DEEPSEEK_API_KEY
    return _create_chat_model(
        tier,
        temperature,
        settings.LLM_PROVIDER,
        key,
        settings.DASHSCOPE_BASE_URL_CHAT,
        settings.DASHSCOPE_MODEL_FLASH,
        settings.DASHSCOPE_MODEL_MAX,
        settings.DEEPSEEK_MODEL_FLASH,
        settings.DEEPSEEK_MODEL_PRO,
        settings.LLM_TIMEOUT_SECONDS,
    )


@lru_cache(maxsize=4)
def _create_local_embeddings(model: str, path: str, dimensions: int, threads: int) -> Embeddings:
    return LocalEmbeddings(model, path, dimensions, threads)


def get_embeddings() -> Embeddings:
    """按配置缓存远程或本地嵌入，提供方在索引构建前确定。"""
    settings = get_settings()
    if settings.EMBEDDING_PROVIDER == "local":
        return _create_local_embeddings(
            settings.LOCAL_EMBEDDING_MODEL, settings.LOCAL_EMBEDDING_PATH,
            settings.embedding_dimensions, settings.LOCAL_EMBEDDING_THREADS,
        )
    return _create_embeddings(
        settings.DASHSCOPE_API_KEY, settings.DASHSCOPE_EMBEDDINGS, settings.DASHSCOPE_BASE_URL_CHAT,
        settings.EMBEDDING_DIM, settings.LLM_TIMEOUT_SECONDS,
    )
