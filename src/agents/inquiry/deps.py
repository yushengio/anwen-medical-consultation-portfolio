from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from pymilvus import MilvusClient
from redis.asyncio import Redis

from src.agents.inquiry.adapters.consultation_repo import PostgresConsultationRepo
from src.agents.inquiry.adapters.milvus_symptoms import MilvusSymptomIndex
from src.agents.inquiry.adapters.mock_appointment import MockAppointmentService
from src.agents.inquiry.adapters.neo4j_graph import Neo4jGraphRepo
from src.agents.inquiry.memory import HealthMemoryStore, MemoryAdapter
from src.agents.inquiry.session_store import InquirySessionStore
from src.core.config import Settings, get_settings
from src.core.llm import get_chat_model, get_embeddings
from src.infra.milvus_client import get_milvus_client_alias
from src.infra.milvus_store import MilvusStore
from src.infra.neo4j_client import get_neo4j_driver
from src.infra.redis_cache import get_checkpointer_redis


@dataclass
class InquiryDeps:
    llm_fast: BaseChatModel
    llm_strong: BaseChatModel
    graph_repo: Neo4jGraphRepo
    symptom_index: MilvusSymptomIndex
    consultation_repo: PostgresConsultationRepo
    appointment_service: MockAppointmentService
    session_store: InquirySessionStore
    settings: Settings
    embeddings: Embeddings
    milvus_client: MilvusClient
    compiled_graph: object | None = None
    memory_store: HealthMemoryStore | None = None

    @property
    def llm(self) -> BaseChatModel:
        return self.llm_fast

    @property
    def neo4j_driver(self):
        return self.graph_repo.driver

    @property
    def embedding_model(self) -> Embeddings:
        return self.embeddings

    @property
    def db_session(self):
        return None


@lru_cache(maxsize=1)
def get_inquiry_deps() -> InquiryDeps:
    settings = get_settings()
    neo4j_driver = get_neo4j_driver()
    get_milvus_client_alias()
    milvus_client = MilvusClient(uri=f"http://{settings.MILVUS_HOST}:{settings.MILVUS_PORT}")
    embeddings = get_embeddings()
    redis: Redis = get_checkpointer_redis()
    deps = InquiryDeps(
        llm_fast=get_chat_model("fast"),
        llm_strong=get_chat_model("strong"),
        graph_repo=Neo4jGraphRepo(neo4j_driver),
        symptom_index=MilvusSymptomIndex(embeddings, milvus_client, collection=settings.symptom_collection),
        consultation_repo=PostgresConsultationRepo(),
        appointment_service=MockAppointmentService(redis),
        session_store=InquirySessionStore(redis, settings.INQUIRY_SESSION_TTL),
        settings=settings,
        embeddings=embeddings,
        milvus_client=milvus_client,
        memory_store=MemoryAdapter(lambda: MilvusStore(
            alias=get_milvus_client_alias(), embeddings=embeddings, dims=settings.embedding_dimensions,
        )),
    )
    from src.agents.inquiry.graph import build_inquiry_graph

    deps.compiled_graph = build_inquiry_graph(deps)
    return deps
