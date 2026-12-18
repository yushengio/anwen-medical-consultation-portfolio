import hashlib

from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langgraph.prebuilt import ToolRuntime

from src.agents.inquiry.memory import clean_fact


def get_user_id(runtime: ToolRuntime):
    context = runtime.context
    return context.user_id if context and context.role == "patient" else None

@tool
async def save_memory(
    content: str,
    runtime: ToolRuntime,
) -> str:
    """按用户明确要求保存原文中的一项健康自述。"""
    user_id = get_user_id(runtime)
    if not user_id:
        return "无法获取用户ID。"
    messages = runtime.state.get("messages", [])
    latest = next((item for item in reversed(messages) if isinstance(item, HumanMessage)), None)
    original = latest.content if latest and isinstance(latest.content, str) else ""
    fact = clean_fact(content)
    if not fact or fact not in original or not any(word in original for word in ("请记住", "帮我记住", "记一下", "记住我")):
        return "未保存，请明确要求记录一项不含联系方式的健康信息。"
    key = hashlib.sha256(fact.casefold().encode()).hexdigest()
    await runtime.store.aput(
        namespace=("users", user_id, "memories"), key=key,
        value={"content": fact, "source": "用户主动自述，尚未临床核验"},
        index=False,
    )
    return "已保存这项健康自述。"


@tool
async def search_memory(
    query: str,
    runtime: ToolRuntime,
) -> str:
    """
    从长期记忆中检索与问题相关的历史信息。
    当需要回忆用户之前说过的内容、历史病情、偏好等时调用。

    Args:
        query: 检索关键词或问题
    """

    user_id = get_user_id(runtime)
    if not user_id:
        return "无法获取用户ID。"

    results = await runtime.store.asearch(
        ("users", user_id, "memories"),
        query=query,
        limit=5,
    )


    if not results:
        return "没有找到相关记忆。"

    memories = [f"- {item.value['content']}" for item in results]
    return "相关历史记忆：\n" + "\n".join(memories)