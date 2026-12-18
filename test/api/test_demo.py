from types import SimpleNamespace

import pytest

from src.agents.workers.report_agent import create_report_agent


async def test_report_worker_guides_to_verified_upload_path():
    result = await create_report_agent().ainvoke({"messages": [{"role": "user", "content": "测试报告"}]})
    assert "报告辅助页上传" in result["messages"][-1].content
    assert "不做诊断" in result["messages"][-1].content


async def test_demo_sends_options_and_bearer(monkeypatch):
    pytest.importorskip("gradio")
    from demos import gradio_rag

    async def request(method, path, token, **kwargs):
        assert method == "POST" and path == "/api/v1/knowledge/search" and token == "test-token"
        assert kwargs["json"] == {
            "question": "测试", "channels": ["doc_rag", "graph_rag"], "doc_type": "guideline", "use_hyde": False,
        }
        return SimpleNamespace(json=lambda: {"answer": "受控回复", "trace": None})

    monkeypatch.setattr(gradio_rag, "api_request", request)
    assert await gradio_rag.knowledge_search("测试", ["doc_rag", "graph_rag"], "guideline", False, "test-token") == (
        "受控回复", None,
    )
    assert gradio_rag.build_demo() is not None


@pytest.mark.asyncio
async def test_demo_inquiry_flag_is_sent_to_chat_api(monkeypatch):
    from demos import gradio_rag

    captured = {}

    async def request(method, path, token, **kwargs):
        captured.update(method=method, path=path, token=token, json=kwargs["json"])
        return SimpleNamespace(json=lambda: {
            "reply": "请描述症状", "inquiry": {"phase": "CLARIFY", "round": 1},
            "trace": {"entry": "first_turn"},
        })

    monkeypatch.setattr(gradio_rag, "api_request", request)
    await gradio_rag.send_turn("我不舒服", "session-1", "test-token", {}, True)

    assert captured == {
        "method": "POST", "path": "/api/v1/chat", "token": "test-token",
        "json": {"message": "我不舒服", "session_id": "session-1", "demo_inquiry": True},
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(("role", "trace_enabled"), [("doctor", True), ("operation", True), ("patient", False), ("doctor", False)])
async def test_trace_controls_follow_backend_role_and_flag(monkeypatch, role, trace_enabled):
    from types import SimpleNamespace

    from demos import gradio_rag

    async def api(method, path, token="", **kwargs):
        data = {"access_token": "test"} if path.endswith("login") else {
            "user_id": "1", "role": role, "department_id": 7 if role == "doctor" else None,
            "demo_trace_enabled": trace_enabled,
        }
        return SimpleNamespace(json=lambda: data)

    monkeypatch.setattr(gradio_rag, "api_request", api)
    result = await gradio_rag.login("name", "password")
    visible = trace_enabled and role in {"doctor", "operation"}

    assert len(result) == 23
    assert all(result[index]["visible"] is visible for index in (13, 14, 15, 22))
    assert all(result[index]["visible"] is (role == "doctor") for index in range(16, 22))


@pytest.mark.asyncio
async def test_prescription_review_never_prechecks_risks(monkeypatch):
    from demos import gradio_rag

    calls = []
    review_result = {"review_id": "c684ef85-7aef-4843-a1b0-a01511453034", "result": {"status": "review"}, "risks": [
        {"id": "dosage:3f9a1c2b7d4e", "check": "dosage", "reason": "剂量超出说明书范围"},
    ]}

    async def request(method, path, token, **kwargs):
        calls.append((method, path, token, kwargs.get("json")))
        if path.endswith("/review"):
            return SimpleNamespace(json=lambda: review_result)
        return SimpleNamespace(json=lambda: {"submission_id": 12, "status": "submitted"})

    monkeypatch.setattr(gradio_rag, "api_request", request)
    result, acknowledgement, _status, review_id = await gradio_rag.prescription_review("处方", "test-token")
    await gradio_rag.prescription_submit(review_id, acknowledgement["value"], "test-token")

    assert result == review_result
    assert review_id == review_result["review_id"]
    assert acknowledgement["choices"] == [("dosage：剂量超出说明书范围", "dosage:3f9a1c2b7d4e")]
    assert acknowledgement["value"] == []
    assert calls[1][3] == {"review_id": review_id, "acknowledged_risks": []}


@pytest.mark.asyncio
async def test_prescription_submit_sends_only_selected_risks_and_review_id(monkeypatch):
    from demos import gradio_rag

    calls = []

    async def request(method, path, token, **kwargs):
        calls.append(kwargs["json"])
        return SimpleNamespace(json=lambda: {"submission_id": 12, "status": "submitted"})

    monkeypatch.setattr(gradio_rag, "api_request", request)
    _result, _status, cleared = await gradio_rag.prescription_submit("review-1", ["dosage:3f9a1c2b7d4e"], "test-token")

    assert calls == [{"review_id": "review-1", "acknowledged_risks": ["dosage:3f9a1c2b7d4e"]}]
    assert cleared == ""


def test_editing_prescription_invalidates_preview_confirmation_and_review_id():
    from demos import gradio_rag

    review_id, result, risks, status = gradio_rag.invalidate_prescription_review()

    assert review_id == "" and result is None
    assert risks["choices"] == [] and risks["value"] == []
    assert "重新审核" in status


@pytest.mark.asyncio
async def test_prescription_without_review_cannot_be_sent(monkeypatch):
    import gradio as gr

    from demos import gradio_rag

    async def request(*args, **kwargs):
        raise AssertionError("无审核 ID 时不能请求提交接口")

    monkeypatch.setattr(gradio_rag, "api_request", request)
    with pytest.raises(gr.Error, match="审核"):
        await gradio_rag.prescription_submit("", [], "test-token")


def test_trace_flag_defaults_off_and_is_limited_to_internal_roles():
    from src.core.config import Settings
    from src.core.demo_trace import trace_allowed

    assert Settings(_env_file=None).DEMO_TRACE_ENABLED is False
    assert not trace_allowed("doctor")
    assert not trace_allowed("operation")
