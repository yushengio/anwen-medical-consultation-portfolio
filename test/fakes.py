from collections import deque
from collections.abc import Iterable
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda
from pydantic import BaseModel, PrivateAttr


def _prompt_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, BaseMessage):
        return str(value.content)
    if isinstance(value, (list, tuple)):
        return "\n".join(_prompt_text(item) for item in value)
    if isinstance(value, dict):
        return "\n".join(_prompt_text(item) for item in value.values())
    return str(value)


class FakeChatModel(BaseChatModel):
    """从响应队列返回固定输出的离线聊天模型。"""

    _responses: deque[Any] = PrivateAttr(default_factory=deque)
    _inputs: list[Any] = PrivateAttr(default_factory=list)

    def __init__(self, responses: Iterable[Any] = ()) -> None:
        super().__init__()
        self._responses = deque(responses)

    @property
    def inputs(self) -> list[Any]:
        return self._inputs

    def assert_exhausted(self) -> None:
        if self._responses:
            raise AssertionError(f"FakeChatModel 剩余未消费响应：{len(self._responses)}")

    @property
    def _llm_type(self) -> str:
        return "fake-chat-model"

    def _next_response(self, input_value: Any) -> Any:
        self._inputs.append(input_value)
        if not self._responses:
            prompt = _prompt_text(input_value)
            raise AssertionError(f"FakeChatModel response queue exhausted; input[:200]={prompt[:200]}")
        return self._responses.popleft()

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        response = self._next_response(messages)
        if isinstance(response, BaseModel):
            content = response.model_dump_json()
        else:
            content = str(response)
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=content))])

    def with_structured_output(self, schema: type[BaseModel], include_raw: bool = False, **kwargs: Any):
        def invoke(input_value: Any) -> BaseModel:
            response = self._next_response(input_value)
            if isinstance(response, schema):
                parsed = response
            elif isinstance(response, dict):
                parsed = schema.model_validate(response)
            else:
                raise AssertionError(
                    f"Structured response must be {schema.__name__} or dict; got {type(response).__name__}"
                )
            if include_raw:
                return {"raw": AIMessage(content=str(response)), "parsed": parsed, "parsing_error": None}
            return parsed

        return RunnableLambda(invoke)
