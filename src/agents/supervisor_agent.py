from langchain.agents import create_agent
from langchain.agents.middleware import SummarizationMiddleware
from langgraph.checkpoint.redis import AsyncRedisSaver

from src.agents.context import UserContext
from src.agents.tools.store_tools import save_memory, search_memory
from src.agents.tools.worker_tools import WORKER_TOOLS
from src.core.config import get_settings
from src.core.llm import get_chat_model, get_embeddings
from src.infra.milvus_client import get_milvus_client_alias
from src.infra.milvus_store import MilvusStore
from src.infra.redis_cache import get_checkpointer_redis

settings = get_settings()

SUPERVISOR_SYSTEM_PROMPT = """你是天宫医疗的智能总助手。

## 你的职责

识别用户意图，调用对应的专项助手处理，整合结果后给出清晰、友好的回复。
你自己不直接回答任何健康、医疗、症状相关的问题，必须通过专项助手完成。

## 可调用的专项助手

- call_inquiry_agent：智慧问诊
  适用：用户描述身体不适、症状，需要分诊建议或预约挂号时
  示例："我头疼发烧"、"肚子疼好几天了"、"不知道该挂什么科"、"有点不舒服"

- call_report_agent：报告解读
  适用：用户上传或描述检验报告、影像报告，需要解读关键指标时
  示例："帮我看看这个血常规报告"、"我的CT结果是什么意思"

- call_drug_agent：药物咨询
  适用：询问用药建议、药物相互作用、处方安全性时
  示例："布洛芬和阿莫西林能一起吃吗"、"我对青霉素过敏能用什么替代"

- call_knowledge_agent：医学知识问答
  适用：询问疾病知识、治疗方案、医学术语解释时
  示例："高血压平时要注意什么"、"糖尿病的早期症状有哪些"

- call_operation_agent：运营数据查询（仅限内部运营人员）
  适用：查询医院就诊量、科室排名、收入统计等运营数据时

## 记忆工具

- search_memory：用户明确询问历史信息时检索。
- save_memory：仅在用户明确要求记住一项健康事实时调用。

## 工作原则

1. 你绝不直接回答健康相关问题。只要用户提到身体不适、症状、不舒服（如"不舒服"、"不太好"、"有点难受"），无论多模糊，都必须调用 call_inquiry_agent。意图不明确时也默认调 call_inquiry_agent。
2. 传递消息规则：调用专项助手时，message 参数必须原样传递用户的原始输入，禁止改写、补充指令或添油加醋。
3. 复杂问题可串联：例如用户描述症状后又问用药，先调用 call_inquiry_agent 再调用 call_drug_agent
4. 患者安全优先：识别到"胸痛"、"呼吸困难"、"意识不清"等急症关键词时，立即提示用户拨打 120 或前往急诊，不要等待问诊流程
5. 语气温和专业：用患者能理解的语言表达，避免过度使用医学术语"""




def _get_embedding_model():
    """返回向量化模型。根据你的实际情况替换。"""
    return get_embeddings()

async def create_supervisor_agent():
    """
    创建带有短期记忆（Redis）和长期记忆（Milvus）的 Supervisor Agent。

    短期记忆：Redis checkpointer，保存当前会话的完整对话历史
    长期记忆：Milvus store，跨会话的语义记忆，Agent 通过工具主动读写
    """

    # ── 短期记忆：Redis Checkpointer（复用 infra 层连接）─────────────

    # 1. 复用项目已有的 checkpointer 专用 Redis 客户端（bytes 模式）
    redis_client = get_checkpointer_redis()

    # 2. 创建 AsyncRedisSaver，并调用 asetup() 初始化 RediSearch 索引
    # asetup() 会在 Redis Stack 中创建 checkpoint / checkpoint_write 两个索引
    # 必须在首次使用前调用一次，索引已存在时自动跳过，可以重复调用
    checkpointer = AsyncRedisSaver(redis_client=redis_client)
    await checkpointer.asetup()


    # ── 长期记忆：Milvus Store ─────────────────────────────────────────
    milvus_alias = get_milvus_client_alias()
    embedding_model = _get_embedding_model()
    store = MilvusStore(
        alias=milvus_alias,
        embeddings=embedding_model,
        dims=settings.embedding_dimensions,
    )

    # 剩余忽略：主要是提示词和工具
    # ── 工具 = 记忆工具 + Worker 工具 ─────────────────────────────────
    tools=[save_memory, search_memory]+ WORKER_TOOLS
    # tools = [save_memory, search_memory] + WORKER_TOOLS



    # 3. 创建 Agent
    llmQwenFlash = get_chat_model("fast")
    llmQwenPro = get_chat_model("strong")



    # ── 创建 Agent ─────────────────────────────────────────────────────
    agent = create_agent(
        model=llmQwenPro,
        tools=tools,
        system_prompt=SUPERVISOR_SYSTEM_PROMPT,
        context_schema=UserContext,
        middleware=[
            SummarizationMiddleware(
                model=llmQwenFlash,
                trigger=[
                    ("tokens", settings.SUMMARIZATION_TRIGGER_TOKENS),
                    ("messages", settings.SUMMARIZATION_TRIGGER_MESSAGES),
                ],
                keep=("messages", settings.SUMMARIZATION_KEEP_MESSAGES),
            )
        ],
        checkpointer=checkpointer, # 短期记忆
        store=store,  # 长期记忆
    )
    return agent


# 模块级单例：避免每次请求都重新创建 agent 和 checkpointer
_supervisor_agent = None


async def get_supervisor_agent():
    """返回全局单例 Agent，首次调用时初始化。"""
    global _supervisor_agent
    if _supervisor_agent is None:
        _supervisor_agent = await create_supervisor_agent()
    return _supervisor_agent
