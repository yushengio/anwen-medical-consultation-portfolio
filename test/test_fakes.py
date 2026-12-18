import pytest
from pydantic import BaseModel

from test.fakes import FakeChatModel


class Greeting(BaseModel):
    text: str


async def test_fake_chat_model_returns_queued_message():
    model = FakeChatModel(["hello"])

    response = await model.ainvoke("greet user")

    assert response.content == "hello"
    assert model.inputs


async def test_fake_chat_model_supports_structured_output():
    model = FakeChatModel([{"text": "hello"}, Greeting(text="goodbye")])
    structured = model.with_structured_output(Greeting)

    first = await structured.ainvoke("emit greeting")
    second = await structured.ainvoke("emit farewell")

    assert first == Greeting(text="hello")
    assert second == Greeting(text="goodbye")
    assert len(model.inputs) == 2


async def test_fake_chat_model_reports_exhausted_queue_prompt():
    model = FakeChatModel()

    try:
        await model.ainvoke("this prompt has no queued response")
    except AssertionError as exc:
        assert "this prompt has no queued response" in str(exc)
    else:
        raise AssertionError("空响应队列必须报错")


async def test_assert_exhausted_reports_remaining_count():
    model = FakeChatModel(["first", "second"])
    with pytest.raises(AssertionError, match="2"):
        model.assert_exhausted()
    await model.ainvoke("consume one")
    with pytest.raises(AssertionError, match="1"):
        model.assert_exhausted()
    await model.ainvoke("consume two")
    model.assert_exhausted()
