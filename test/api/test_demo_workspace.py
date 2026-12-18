import pytest


def test_reset_clears_previous_identity_and_all_workspace_data():
    from demos.gradio_rag import reset_workspace
    values=reset_workspace()
    assert values[0] == "" and values[1] == {}
    assert "请登录" in values[3]
    assert all(not value for value in [values[4],values[5],values[7],values[9],values[11],values[12]])
    assert len(values) == 49
    assert all(values[index]["visible"] is False for index in range(38, 48))
    assert values[48] == ""


@pytest.mark.asyncio
async def test_login_identity_is_loaded_from_backend(monkeypatch):
    from types import SimpleNamespace

    from demos import gradio_rag
    calls=[]
    async def api(method,path,token="",**kwargs):
        calls.append((method,path,token))
        data={"access_token":"test"} if path.endswith("login") else {"user_id":"1","role":"doctor","department_id":7}
        return SimpleNamespace(json=lambda:data)
    monkeypatch.setattr(gradio_rag,"api_request",api)
    result=await gradio_rag.login("name","password")
    assert calls[1] == ("GET","/api/v1/auth/me","test")
    assert "doctor" in result[3] and "7" in result[3]
    assert result[5]["__type__"] == "update" and result[5]["visible"] is False


@pytest.mark.asyncio
async def test_management_controls_follow_server_role_not_form_input(monkeypatch):
    from types import SimpleNamespace

    from demos import gradio_rag
    async def api(method,path,token="",**kwargs):
        data={"access_token":"test"} if path.endswith("login") else {"user_id":"1","role":"operation","department_id":None}
        return SimpleNamespace(json=lambda:data)
    monkeypatch.setattr(gradio_rag,"api_request",api)
    result=await gradio_rag.login("user","password")
    assert result[5]["visible"] is True


def test_chart_renderer_accepts_only_table_derived_json():
    from demos.gradio_rag import safe_chart
    table={"columns":["科室","数量"],"rows":[["</script><img src=x>",3]]}
    result=safe_chart(table)
    assert result["series"][0]["data"] == [3]
    assert "formatter" not in str(result)
    assert result["tooltip"]["renderMode"] == "richText"


def test_reset_dataframe_update_can_be_constructed_with_gradio():
    import gradio as gr

    from demos.gradio_rag import reset_workspace
    update={key:value for key,value in reset_workspace()[6].items() if key != "__type__"}
    component=gr.Dataframe(**update)
    assert component.headers == []


def test_prescription_callbacks_share_review_state_and_logout_resets_it():
    from demos import gradio_rag

    app = gradio_rag.build_demo()
    callbacks = {getattr(fn.fn, "__name__", ""): fn for fn in app.fns.values()}
    review_state = callbacks["prescription_review"].outputs[-1]

    assert callbacks["prescription_submit"].inputs[0] is review_state
    assert callbacks["prescription_submit"].outputs[-1] is review_state
    assert callbacks["invalidate_prescription_review"].outputs[0] is review_state
    assert callbacks["reset_workspace"].outputs[-1] is review_state
    assert len(callbacks["reset_workspace"].outputs) == len(gradio_rag.reset_workspace())
