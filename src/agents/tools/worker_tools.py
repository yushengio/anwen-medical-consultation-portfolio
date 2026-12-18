# src/agents/worker_tools.py

import asyncio
import json

from langchain_core.tools import tool
from langgraph.prebuilt import ToolRuntime

from src.agents.context import UserContext
from src.agents.inquiry.service import get_inquiry_service
from src.agents.knowledge.sql_policy import SQLAccess
from src.agents.operations import run_query
from src.agents.workers.drug_agent import get_drug_agent
from src.agents.workers.knowledge_agent import get_knowledge_agent
from src.agents.workers.report_agent import get_report_agent
from src.core.llm import get_chat_model
from src.infra.database import AsyncSessionLocal
from src.infra.redis_cache import get_redis_client


# 仅第一轮会发起调用
@tool(return_direct=True)
async def call_inquiry_agent(message: str, runtime: ToolRuntime[UserContext]) -> str:
    """
    启动智慧问诊流程。
    适用场景：患者首次描述症状、询问挂哪个科室时。
    后续多轮对话由系统自动路由，无需再次调用此工具。

    Args:
        message    : 患者描述的症状或问诊需求
    """
    if runtime.context is None or runtime.context.role != "patient":
        return "当前账号无权发起患者问诊。"
    result = await get_inquiry_service().handle_turn(runtime.context, message, start=True)
    return result.reply




@tool
async def call_report_agent(message: str) -> str:
    """
    调用报告解读Agent，解读患者的检验报告或影像报告。
    适用场景：患者上传了报告需要解读、询问报告中某项指标含义时。
    message: 报告内容描述或患者的具体问题。
    """
    agent = get_report_agent()
    result = await agent.ainvoke(
        {"messages": [{"role": "user", "content": message}]}
    )
    return result["messages"][-1].content


@tool(return_direct=True)
async def call_drug_agent(message: str, runtime: ToolRuntime[UserContext]) -> str:
    """
    调用药物Agent，进行药物推荐、药物交互检测或处方审查。
    适用场景：询问用什么药、多种药物能否同服、处方是否安全时。
    message: 患者的用药问题或处方信息。
    """
    context = runtime.context
    if context is None or context.role not in {"patient", "doctor", "pharmacist"}:
        return "当前账号无权访问用药知识。"
    agent = await asyncio.to_thread(get_drug_agent, context=context)
    result = await agent.ainvoke(
        {"messages": [{"role": "user", "content": message}]}
    )
    return result["messages"][-1].content


@tool(return_direct=True)
async def call_knowledge_agent(message: str, runtime: ToolRuntime[UserContext]) -> str:
    """
    调用知识问答Agent，回答医学知识类问题。
    适用场景：询问疾病知识、治疗方案、医学术语解释、文献检索时。
    message: 患者或医生的医学知识问题。
    """
    context = runtime.context
    if context is None or context.role not in {"patient", "doctor", "pharmacist"}:
        return "当前账号无权访问医学知识。"
    async with AsyncSessionLocal() as db:
        agent = await asyncio.to_thread(get_knowledge_agent, db, context=context)
        result = await agent.ainvoke({"messages": [{"role": "user", "content": message}]})
        return result["messages"][-1].content


@tool(return_direct=True)
async def call_operation_agent(message: str, runtime: ToolRuntime[UserContext]) -> str:
    """
    调用运营数据Agent，查询医院运营统计数据。
    适用场景：运营人员询问就诊量、收入、科室排名等运营数据时。
    message: 运营人员的数据查询需求（自然语言）。
    """
    context = runtime.context
    if context is None or not SQLAccess(context.user_id, context.role, context.department_id).permitted:
        return "当前账号无权查询运营数据。"
    async with AsyncSessionLocal() as db:
        result = await run_query(message, context, get_chat_model("strong"), db, await get_redis_client())
        if result["status"] == "success":
            return "查询结果【来源：运营数据库】：" + json.dumps(result["table"], ensure_ascii=False, allow_nan=False)
        if result["status"] == "empty":
            return "授权范围内没有符合条件的统计记录。"
        return result["message"]


# 所有 Worker 工具列表，供 Supervisor 使用
WORKER_TOOLS = [
    call_inquiry_agent,
    call_report_agent,
    call_drug_agent,
    call_knowledge_agent,
    call_operation_agent,
]
