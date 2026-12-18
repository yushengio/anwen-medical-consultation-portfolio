"""症状提取的结构化输出模型。"""

from pydantic import BaseModel, Field


class SymptomsOutput(BaseModel):
    """LLM 结构化输出的 Schema。with_structured_output 会强制 LLM 按此格式返回。"""
    symptoms: list[str] = Field(
        description="从用户描述中提取并标准化后的医学症状术语列表，无症状时为空列表"
    )
