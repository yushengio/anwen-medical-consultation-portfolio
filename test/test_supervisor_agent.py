import uuid

import pytest

from src.agents.context import UserContext
from src.agents.supervisor_agent import get_supervisor_agent

pytestmark = pytest.mark.integration


async def chat_endpoint(user_id: str, session_id: str, message: str) -> str:
    agent = await get_supervisor_agent()
    result = await agent.ainvoke(
        {"messages": [{"role": "user", "content": message}]},
        config={"configurable": {"thread_id": f"{user_id}:{session_id}"}},
        context=UserContext(user_id=user_id, session_id=session_id),
    )
    return result["messages"][-1].content


# @pytest.mark.asyncio
async def test_supervisor_agent():
    result = await chat_endpoint("1234","AEEEEA", "你好，我是雷丰阳")
    print(result)


async def test_agent_memory():
    """验证短期记忆：同一 thread_id 下第二轮能记住第一轮的内容"""
    # 第一轮：自我介绍
    reply1 = await chat_endpoint("1123", "ATDAAS", "你好，我叫雷丰阳")
    print(f"\n第一轮回复：{reply1}")

    # 第二轮：考察记忆
    reply2 = await chat_endpoint("1123", "ATDAAS", "我是谁？")
    print(f"第二轮回复：{reply2}")

    # 断言：第二轮回复应包含名字
    assert "雷丰阳" in reply2, f"Agent 应该记住用户名字，实际回复：{reply2}"

    # 第三轮：新会话
    reply3 = await chat_endpoint("1123", "7783AAA", "我是谁？")
    print(f"第三轮回复：{reply3}")

async def test_agent_summarization_middleware():
    """测试摘要中间件：消息达到阈值触发压缩，历史信息保留"""
    thread_id = "1123"
    session_id = "ATDAAS"

    # 轮次1：写入基础信息
    reply1 = await chat_endpoint(thread_id, session_id, "你好，我叫雷丰阳")
    print(f"\n【轮1】回复：{reply1}")

    # 轮次2
    reply2 = await chat_endpoint(thread_id, session_id, "帮我写一个简单python加法函数")
    print(f"\n【轮2】回复：{reply2}")

    # 轮次3
    reply3 = await chat_endpoint(thread_id, session_id, "给函数增加浮点数兼容")
    print(f"\n【轮3】回复：{reply3}")

    # 轮次4
    reply4 = await chat_endpoint(thread_id, session_id, "加上异常捕获")
    print(f"\n【轮4】回复：{reply4}")
    # 当前消息总数到达4条，即将达到触发临界点


def new_session() -> str:
    """每次测试生成唯一 session_id，防止不同测试/不同执行轮次的 checkpoint 互相污染。"""
    return uuid.uuid4().hex[:8]


async def test_agent_store():
    """验证长期记忆：跨会话记忆
    第一个 session 写入病史 → 第二个全新 session 能检索到
    """
    # ── 第一轮：用新会话写入病史 ──────────────────────────────────────────
    session_1 = new_session()
    resp1 = await chat_endpoint("2244", session_1, "你好，我叫张三，有新冠病史")
    print(f"\n[写入] 回复：{resp1}")


    resp1 = await chat_endpoint("2244", session_1, "我对樱桃过敏")
    print(f"\n[写入] 回复：{resp1}")


    # ── 第二轮：换一个全新会话，查询病史（跨会话长期记忆） ───────────────
    session_2 = new_session()  # 与 session_1 不同，短期记忆里没有上文
    resp2 = await chat_endpoint("2244", session_2, "我有什么病史和过敏史？")
    print(f"[检索] 回复：{resp2}")

    assert "新冠" in resp2, f"长期记忆应能跨会话检索到新冠病史，实际回复：{resp2}"
