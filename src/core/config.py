# 读取环境变量
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings

BASE_DIR = Path(__file__).resolve().parents[2]


class ConfigError(RuntimeError):
    """应用运行配置缺失或无效。"""


class Settings(BaseSettings):
    APP_NAME: str = "tiangong-agent"
    APP_ENV: str = "dev"
    APP_DEBUG: bool = True
    DEMO_API_URL: str = "http://127.0.0.1:8000"

    DB_HOST: str = "localhost"
    DB_PORT: int = 5432
    DB_USER: str = "medical"
    DB_PASSWORD: str = "medical123"
    DB_NAME: str = "medical_db"

    AUTH_JWT_SECRET: SecretStr = SecretStr("")
    CHAT_REQUESTS_PER_MINUTE: int = Field(default=20, ge=1)
    SUMMARIZATION_TRIGGER_TOKENS: int = Field(default=4000, ge=1)
    SUMMARIZATION_TRIGGER_MESSAGES: int = Field(default=12, ge=1)
    SUMMARIZATION_KEEP_MESSAGES: int = Field(default=12, ge=1)
    DEMO_TRACE_ENABLED: bool = False
    LLM_TIMEOUT_SECONDS: float = Field(default=15, gt=0)
    AUTH_TOKEN_MINUTES: int = Field(default=30, ge=1, le=1440)

    # Redis
    REDIS_HOST: str = "localhost"
    REDIS_PORT: int = 6379
    REDIS_PASSWORD: str = ""
    REDIS_DB: int = 0

    # MinIO
    MINIO_ENDPOINT: str = "localhost:9000"
    MINIO_ACCESS_KEY: str = "minioadmin"
    MINIO_SECRET_KEY: str = "minioadmin"
    MINIO_BUCKET: str = "knowledge-docs"
    MINIO_SECURE: bool = False

    # Milvus
    MILVUS_HOST: str = "localhost"
    MILVUS_PORT: int = 19530
    KNOWLEDGE_COLLECTION: str = "knowledge_docs_hybrid_v1"
    MEMORY_COLLECTION: str = "agent_long_term_memory"

    # Neo4j
    NEO4J_URI: str = "bolt://localhost:7687"
    NEO4J_USER: str = "neo4j"
    NEO4J_PASSWORD: str = "medical123"

    # 模型服务配置
    LLM_PROVIDER: Literal["dashscope", "deepseek"] = "dashscope"
    DASHSCOPE_API_KEY: str = ""
    DASHSCOPE_MODEL_FLASH: str = "qwen3.7-flash"
    DASHSCOPE_MODEL_MAX: str = "qwen3.7-max-2026-06-08"
    DASHSCOPE_EMBEDDINGS: str = "qwen3.7-text-embedding"
    DASHSCOPE_BASE_URL_CHAT: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    EMBEDDING_DIM: int = 1024
    EMBEDDING_PROVIDER: Literal["dashscope", "local"] = "dashscope"
    LOCAL_EMBEDDING_MODEL: Literal["BAAI/bge-small-zh-v1.5"] = "BAAI/bge-small-zh-v1.5"
    LOCAL_EMBEDDING_PATH: str = str(BASE_DIR / "data/models/bge-small-zh-v1.5")
    LOCAL_EMBEDDING_THREADS: int = Field(default=4, ge=1, le=32)
    RERANK_MODEL: str = "qwen3-rerank"

    DEEPSEEK_API_KEY: str = ""
    DEEPSEEK_MODEL_FLASH: str = "deepseek-v4-flash"
    DEEPSEEK_MODEL_PRO: str = "deepseek-v4-pro"

    MINERU_API_URL: str = "http://localhost:8000"
    MINERU_TIMEOUT: int = 300
    MINERU_BACKEND: str = "pipeline"

    INQUIRY_MAX_ROUNDS: int = 10
    INQUIRY_MAX_ASK_PER_ROUND: int = 3
    INQUIRY_SESSION_TTL: int = 3600
    SYMPTOM_SIMILARITY_THRESHOLD: float = 0.85

    PRESCRIPTION_RULES_FILE: str = ""
    PRESCRIPTION_REVIEW_TTL_SECONDS: int = Field(default=1800, ge=1)
    REPORT_MAX_BYTES: int = Field(default=1048576,ge=1024,le=10485760)
    REPORT_MAX_CHARS: int = Field(default=40000,ge=100,le=100000)
    REPORT_MAX_PAGES: int = Field(default=20,ge=1,le=50)
    REPORT_PARSE_TIMEOUT_SECONDS: float = Field(default=10,gt=0,le=60)
    REPORT_MODEL_TIMEOUT_SECONDS: float = Field(default=30,gt=0,le=90)
    REPORT_PARSER_MEMORY_MB: int = Field(default=256,ge=64,le=1024)
    REPORT_TTL_SECONDS: int = Field(default=86400,ge=300,le=604800)

    # 多模态
    VL_MODEL: str = ""

    LOG_LEVEL: str = "DEBUG"
    LOG_DIR: str = "logs"

    @property
    def embedding_dimensions(self) -> int:
        return 512 if self.EMBEDDING_PROVIDER == "local" else self.EMBEDDING_DIM

    @property
    def embedding_model_id(self) -> str:
        return self.LOCAL_EMBEDDING_MODEL if self.EMBEDDING_PROVIDER == "local" else self.DASHSCOPE_EMBEDDINGS

    @property
    def knowledge_collection(self) -> str:
        return self.KNOWLEDGE_COLLECTION + "_local_bge_small_zh_v1_5" if self.EMBEDDING_PROVIDER == "local" else self.KNOWLEDGE_COLLECTION

    @property
    def symptom_collection(self) -> str:
        return "symptom_index_local_bge_small_zh_v1_5" if self.EMBEDDING_PROVIDER == "local" else "symptom_index"

    @property
    def memory_collection(self) -> str:
        return self.MEMORY_COLLECTION + "_local_bge_small_zh_v1_5" if self.EMBEDDING_PROVIDER == "local" else self.MEMORY_COLLECTION

    @property
    def DATABASE_URL(self) -> str:
        return (
            f"postgresql+asyncpg://{self.DB_USER}:{self.DB_PASSWORD}"
            f"@{self.DB_HOST}:{self.DB_PORT}/{self.DB_NAME}"
        )

    # 指定环境变量文件
    model_config = {"env_file": BASE_DIR / ".env", "env_file_encoding": "utf-8"}

# 保存到内存缓存中。以后直接获取。
@lru_cache  # lru 把对象实例保存到内存中。这是一种单例的实现
def get_settings() -> Settings:
    return Settings()
