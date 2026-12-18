"""报告上传入口指引；聊天文本不冒充已上传报告。"""
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

REPORT_GUIDANCE = "请在报告辅助页上传文本或带文本层的PDF。系统仅核对报告提供的检验结果和参考范围，不做诊断；扫描件及图片暂不支持。请携原报告到医院就诊。"


def create_report_agent():
    async def reply(_):
        return {"messages": [AIMessage(content=REPORT_GUIDANCE)]}

    return RunnableLambda(reply)


def get_report_agent():
    return create_report_agent()
