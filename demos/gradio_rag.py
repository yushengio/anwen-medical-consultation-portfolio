"""本地 Gradio 工作台，通过 API 使用当前账号的权限。"""
import asyncio
from pathlib import Path
from uuid import uuid4

import gradio as gr
import httpx

from src.core.config import get_settings

DOC_TYPES = [("指南", "guideline"), ("说明书", "drug_instruction"), ("制度", "sop"), ("文献", "literature")]
SCOPES = [
    ("受限", "restricted"), ("公开给已登录账号", "public"), ("患者", "patient"),
    ("医生科室", "doctor"), ("药师", "pharmacist"), ("运营", "operation"),
]
CHANNELS = [("文档", "doc_rag"), ("图谱", "graph_rag"), ("统计", "nl2sql")]


async def api_request(method: str, path: str, token: str = "", **kwargs):
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    try:
        async with httpx.AsyncClient(base_url=get_settings().DEMO_API_URL, timeout=90) as client:
            reply = await client.request(method, path, headers=headers, **kwargs)
        reply.raise_for_status()
        return reply
    except httpx.HTTPStatusError as error:
        status = error.response.status_code
        message = {
            401: "请核对账号和密码，或重新登录。", 403: "当前账号无权执行该操作。",
            422: "请检查输入字段。", 429: "请求过于频繁，请稍后重试。",
        }.get(status, "后端暂无法处理此请求。")
        raise gr.Error(message) from None
    except httpx.HTTPError:
        raise gr.Error("无法连接后端服务。") from None


async def login(username, password):
    response = await api_request("POST", "/api/v1/auth/login", json={"username": username, "password": password})
    token = response.json()["access_token"]
    identity = (await api_request("GET", "/api/v1/auth/me", token)).json()
    session = uuid4().hex
    trace_enabled = identity.get("demo_trace_enabled") is True
    return (
        token,
        {session: {"chat": []}},
        gr.update(choices=[(session[:8], session)], value=session),
        f"当前账号 {identity['user_id']} · {identity['role']} · 科室 {identity.get('department_id') or '—'}",
        "",
        *(gr.update(visible=identity["role"] == "operation") for _ in range(8)),
        *(gr.update(visible=trace_enabled) for _ in range(3)),
        *(gr.update(visible=identity["role"] == "doctor") for _ in range(6)),
        gr.update(value=False, visible=trace_enabled),
    )


def reset_workspace():
    return ("", {}, gr.update(choices=[],value=None), "请登录，访问范围由服务端账号决定。", [], "",
            gr.update(headers=[],value=[],column_count=0), None, "", [], gr.update(choices=[],value=None), {}, {},
            gr.update(choices=[],value=None), None, None, "", "", "", "", "", "", "通用","restricted",0,
            "guideline","",True,["doc_rag","graph_rag"],"", *(gr.update(visible=False) for _ in range(8)),
            *(gr.update(value=None, visible=False) for _ in range(3)),
            gr.update(value="", visible=False), gr.update(visible=False),
            gr.update(value=None, visible=False), gr.update(choices=[], value=[], visible=False),
            gr.update(visible=False), gr.update(value="", visible=False),
            gr.update(value=False, visible=False), "")


def new_session(histories):
    if len(histories) >= 50:
        raise gr.Error("本页会话数量已达上限，请重新登录以清理页面会话。")
    session=uuid4().hex
    histories={**histories,session:{"chat":[]}}
    return histories,gr.update(choices=[(key[:8],key) for key in histories],value=session)


def switch_session(session,histories):
    current=histories.get(session,{})
    table=current.get("table",{"columns":[],"rows":[]})
    return (current.get("chat",[]),gr.update(headers=table["columns"],value=table["rows"],column_count=len(table["columns"])),
            safe_chart(table),"", "",None,None,None)


async def inquire(question, session, token):
    response = await api_request("POST", "/api/v1/chat", token, json={"message": question, "session_id": session})
    return response.json()["reply"]


async def send_turn(question,session,token,histories,demo_inquiry=False):
    if not token or not session or not question.strip():
        raise gr.Error("请先登录并填写当前消息。")
    data=(await api_request("POST","/api/v1/chat",token,json={
        "message":question,"session_id":session,"demo_inquiry":demo_inquiry,
    })).json()
    current={**histories.get(session,{})}
    current["chat"]=[*current.get("chat",[]),{"role":"user","content":question},{"role":"assistant","content":data["reply"]}]
    histories={**histories,session:current}
    phase=data.get("inquiry") or {}
    status=(f"阶段：{phase.get('phase','对话')} · 第{phase.get('round',0)}轮" if phase else "回复已完成")
    if data.get("error"):
        status="本次处理超时，请重试；原会话保留。"
    return histories,current["chat"],status,"",data.get("trace")


async def knowledge_search(question, channels, doc_type, use_hyde, token):
    response = await api_request("POST", "/api/v1/knowledge/search", token, json={
        "question": question, "channels": channels, "doc_type": doc_type or "", "use_hyde": use_hyde,
    })
    data = response.json()
    return data["answer"], data.get("trace")


async def upload(file, doc_type, category, scope, department, token):
    if not file:
        raise gr.Error("请选择文档。")
    path = Path(file)
    content = await asyncio.to_thread(path.read_bytes)
    response = await api_request(
        "POST", "/api/v1/knowledge/upload", token,
        files={"file": (path.name, content)},
        data={"doc_type": doc_type, "category": category, "scope": scope, "department_id": int(department or 0)},
    )
    return f"已导入 {response.json()['chunks']} 个分块。"


async def list_documents(token):
    result=(await api_request("GET","/api/v1/knowledge/docs",token)).json()["documents"]
    return result,gr.update(choices=[row["doc_name"] for row in result],value=None)


async def delete_document(name,token):
    from urllib.parse import quote
    if not name:
        raise gr.Error("请选择要撤权删除的文档。")
    result=(await api_request("DELETE","/api/v1/knowledge/docs/"+quote(name,safe=""),token)).json()
    return result["message"]


def safe_chart(table):
    from src.agents.operations import chart_option
    # 只从显示的表格重建白名单配置，忽略任何任意脚本或formatter。
    return chart_option(table)


async def operations(question, session, token):
    result=(await api_request("POST","/api/v1/operations/query",token,json={"message":question,"session_id":session})).json()
    table=result.get("table",{"columns":[],"rows":[]})
    status={"success":"查询完成。","empty":"当前授权范围内无结果。"}
    return gr.update(headers=table["columns"],value=table["rows"],column_count=len(table["columns"])),safe_chart(table),status.get(result["status"],result.get("message","查询暂时不可用。"))


async def run_operations(question,session,token,histories):
    result=(await api_request("POST","/api/v1/operations/query",token,json={"message":question,"session_id":session})).json()
    table=result.get("table",{"columns":[],"rows":[]})
    histories={**histories,session:{**histories.get(session,{}),"table":table}}
    info={"success":"查询完成。继续追问可沿用当前会话。","empty":"当前授权范围内无结果。"}.get(result["status"],result.get("message","查询失败"))
    return (histories,gr.update(headers=table["columns"],value=table["rows"],column_count=len(table["columns"])),
            safe_chart(table),info,result.get("trace"))


async def prescription_review(question, token):
    if not question.strip():
        raise gr.Error("请填写处方信息。")
    result = (await api_request(
        "POST", "/api/v1/prescriptions/review", token, json={"question": question},
    )).json()
    risk_choices = [
        (f"{item['check']}：{item['reason']}", item["id"])
        for item in result.get("risks", [])
    ]
    return result, gr.update(choices=risk_choices, value=[]), "审核完成。", result["review_id"]


def invalidate_prescription_review():
    return "", None, gr.update(choices=[], value=[]), "处方已修改，请重新审核。"


async def prescription_submit(review_id, acknowledged, token):
    if not review_id:
        raise gr.Error("请先完成处方审核。")
    risk_ids = [item for item in (acknowledged or []) if item]
    result = (await api_request(
        "POST", "/api/v1/prescriptions/submit", token,
        json={"review_id": review_id, "acknowledged_risks": risk_ids},
    )).json()
    return result, "处方已提交。", ""


async def report_list(token):
    rows=(await api_request("GET","/api/v1/reports",token)).json()["reports"]
    return gr.update(choices=[(row["filename"]+" · "+row["report_id"][:8],row["report_id"]) for row in rows],value=None)


async def report_upload(file,symptoms,token):
    if not file:
        raise gr.Error("请选择文本或PDF报告。")
    path=Path(file)
    data=await asyncio.to_thread(path.read_bytes)
    result=(await api_request("POST","/api/v1/reports",token,files={"file":(path.name,data)},data={"symptoms":symptoms})).json()
    return {key:value for key,value in result.items() if key != "pages"},result.get("pages",[]),result["message"]


async def report_read(report_id,token):
    if not report_id:
        raise gr.Error("请先刷新并选择本人报告。")
    result=(await api_request("GET","/api/v1/reports/"+report_id,token)).json()
    return {key:value for key,value in result.items() if key != "pages"},result["pages"],result["message"]


async def report_delete(report_id,token):
    if not report_id:
        raise gr.Error("请选择本人报告。")
    result=(await api_request("DELETE","/api/v1/reports/"+report_id,token)).json()
    return {},{},result["message"]


CHART_JS = """
const target=element.querySelector('.chart-canvas');
const chart=window.echarts.init(target,null,{renderer:'svg'});
function render(){
 chart.clear();
 if(props.value && props.value.series){ chart.setOption(props.value,{notMerge:true}); }
 element.querySelector('.empty-chart').style.display=props.value&&props.value.series?'none':'block';
 chart.resize();
}
watch('value',render);
const observer=new ResizeObserver(()=>chart.resize());observer.observe(target);
render();
"""


def build_demo():
    assets=Path(__file__).resolve().parent/"assets/echarts"
    gr.set_static_paths(paths=[str(assets)])
    with gr.Blocks(title="天宫医疗工作台",delete_cache=(3600,3600)) as app:
        token,histories=gr.State(""),gr.State({})
        gr.Markdown("# 天宫医疗 / 工作台\n分诊建议 · 证据检索 · 报告辅助")
        gr.Markdown("仅供辅助参考，不能作为诊断依据。症状加重请及时就医；急症请拨打120或前往急诊。")
        with gr.Row():
            username=gr.Textbox(label="账号",scale=2)
            password=gr.Textbox(label="密码",type="password",scale=2)
            connect=gr.Button("登录",variant="primary")
            disconnect=gr.Button("退出")
        status=gr.Markdown("请登录，访问范围由服务端账号决定。")
        with gr.Row():
            session=gr.Dropdown(choices=[],label="当前会话",scale=4)
            create=gr.Button("新建会话")
        with gr.Tab("智慧问诊"):
            chat=gr.Chatbot(label="问诊记录",height=380,allow_file_downloads=False)
            turn_status=gr.Markdown("")
            message=gr.Textbox(label="当前消息",placeholder="描述不适，或对上一轮问题作答。挂号前需要您的确认。",lines=2)
            inquiry_demo_mode=gr.Checkbox(label="演示问诊",value=False,visible=False)
            send=gr.Button("发送",variant="primary")
            inquiry_trace=gr.JSON(label="问诊过程",visible=False)
        with gr.Tab("知识检索"):
            query=gr.Textbox(label="查询问题",lines=2)
            with gr.Row():
                channels=gr.CheckboxGroup(CHANNELS,value=["doc_rag","graph_rag"],label="通道")
                doc_filter=gr.Dropdown([("全部",""),*DOC_TYPES],value="",label="文档类型")
                hyde=gr.Checkbox(label="HyDE",value=True)
            answer=gr.Textbox(label="证据、引用与通道状态",interactive=False,lines=12)
            knowledge_trace=gr.JSON(label="检索过程",visible=False)
            gr.Button("检索",variant="primary").click(
                knowledge_search,[query,channels,doc_filter,hyde,token],[answer,knowledge_trace])
        with gr.Tab("文档管理"):
            gr.Markdown("历史未审核资料默认受限；文档上传与撤权删除仅对服务端运营账号开放。")
            with gr.Row():
                with gr.Column():
                    file=gr.File(label="原始文档",type="filepath",visible=False)
                    doc_type=gr.Dropdown(DOC_TYPES,value="guideline",label="文档类型",visible=False)
                    category=gr.Textbox(label="分类",value="通用",visible=False)
                    scope=gr.Dropdown(SCOPES,value="restricted",label="文档可见范围",visible=False)
                    department=gr.Number(label="医生科室编号",value=0,precision=0,visible=False)
                    uploaded=gr.Textbox(label="管理结果",interactive=False,visible=False)
                    upload_button=gr.Button("上传并索引",variant="primary",visible=False)
                    upload_button.click(upload,[file,doc_type,category,scope,department,token],uploaded)
                with gr.Column():
                    doclist=gr.JSON(label="当前可管理或可访问的文档")
                    docselector=gr.Dropdown(choices=[],label="选择文档")
                    refresh=gr.Button("读取文档列表")
                    refresh.click(list_documents,token,[doclist,docselector])
                    delete_button=gr.Button("撤权并删除所选文档",variant="stop",visible=False)
                    delete_button.click(delete_document,[docselector,token],uploaded).then(list_documents,token,[doclist,docselector])
        with gr.Tab("运营统计"):
            ask=gr.Textbox(label="统计问题",placeholder="上个月各科室问诊量 → 按周拆分")
            info=gr.Markdown("")
            table=gr.Dataframe(label="查询结果",interactive=False)
            chart=gr.HTML(value=None,html_template='<div class="chart-canvas" style="height:340px;width:100%"></div><p class="empty-chart">查询后在此显示图表</p>',
                head='<script src="/gradio_api/file='+assets.as_posix()+'/echarts.min.js"></script>',js_on_load=CHART_JS)
            operations_trace=gr.JSON(label="ChatBI查询过程",visible=False)
            gr.Button("运行统计",variant="primary").click(
                run_operations,[ask,session,token,histories],[histories,table,chart,info,operations_trace])
        with gr.Tab("处方审核"):
            prescription_review_id=gr.State("")
            prescription_question=gr.Textbox(label="处方信息",lines=5,visible=False)
            prescription_review_button=gr.Button("审核处方",visible=False)
            prescription_result=gr.JSON(label="四路校验与阻断原因",visible=False)
            risk_ack=gr.CheckboxGroup(label="确认风险项目",choices=[],value=[],visible=False)
            prescription_submit_button=gr.Button("提交处方",variant="primary",visible=False)
            prescription_status=gr.Markdown("",visible=False)
            prescription_review_button.click(
                prescription_review,[prescription_question,token],
                [prescription_result,risk_ack,prescription_status,prescription_review_id])
            prescription_submit_button.click(
                prescription_submit,[prescription_review_id,risk_ack,token],
                [prescription_result,prescription_status,prescription_review_id])
            prescription_question.input(
                invalidate_prescription_review,
                outputs=[prescription_review_id,prescription_result,risk_ack,prescription_status])
        with gr.Tab("报告辅助"):
            gr.Markdown("支持文本与带文本层的PDF，默认1MB。仅比较报告自带范围；扫描件和图片暂不支持。")
            reportfile=gr.File(label="报告文件",type="filepath",file_types=[".txt",".pdf"])
            symptoms=gr.Textbox(label="当前症状（可选）")
            reportmessage=gr.Textbox(label="辅助提示",interactive=False,lines=4)
            reportresult=gr.JSON(label="结构化条目与核对状态")
            reportpages=gr.JSON(label="原文页码与证据")
            gr.Button("开始核对").click(report_upload,[reportfile,symptoms,token],[reportresult,reportpages,reportmessage])
            reportselect=gr.Dropdown(choices=[],label="本人报告")
            gr.Button("刷新本人报告").click(report_list,token,reportselect)
            gr.Button("查看所选报告").click(report_read,[reportselect,token],[reportresult,reportpages,reportmessage])
            gr.Button("删除所选报告",variant="stop").click(report_delete,[reportselect,token],[reportresult,reportpages,reportmessage]).then(report_list,token,reportselect)
        outputs=[token,histories,session,status,chat,answer,table,chart,info,doclist,docselector,reportresult,reportpages,
                 reportselect,reportfile,file,message,query,ask,uploaded,reportmessage,symptoms,category,scope,department,
                 doc_type,doc_filter,hyde,channels,turn_status]
        management_controls=[file,doc_type,category,scope,department,uploaded,upload_button,delete_button]
        outputs.extend(management_controls)
        prescription_controls=[prescription_question,prescription_review_button,prescription_result,
                               risk_ack,prescription_submit_button,prescription_status]
        outputs.extend([inquiry_trace,knowledge_trace,operations_trace])
        outputs.extend(prescription_controls)
        outputs.append(inquiry_demo_mode)
        outputs.append(prescription_review_id)
        connect.click(reset_workspace,outputs=outputs).then(
            login,[username,password],[token,histories,session,status,password,*management_controls,
                                      inquiry_trace,knowledge_trace,operations_trace,*prescription_controls,
                                      inquiry_demo_mode])
        disconnect.click(reset_workspace,outputs=outputs).then(lambda:"",outputs=password)
        create.click(new_session,histories,[histories,session])
        session.change(switch_session,[session,histories],[chat,table,chart,info,answer,
                                                          inquiry_trace,knowledge_trace,operations_trace])
        send.click(send_turn,[message,session,token,histories,inquiry_demo_mode],
                   [histories,chat,turn_status,message,inquiry_trace])
    return app


if __name__ == "__main__":
    build_demo().launch(server_name="127.0.0.1",share=False,max_file_size="1mb",
        theme=gr.themes.Soft(primary_hue="teal"),css=".gradio-container {max-width:1180px!important;margin:auto} h1 {letter-spacing:-.03em} footer {display:none!important}")
