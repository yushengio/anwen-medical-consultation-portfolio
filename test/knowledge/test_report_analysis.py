import pytest


@pytest.mark.asyncio
async def test_report_values_ranges_and_page_evidence_are_verified(fake_llm):
    from src.agents.reports.analysis import analyze_pages
    model = fake_llm([{"items":[
        {"name":"白细胞","raw_value":"12.0","unit":"10^9/L","reference":"3.5-9.5","page":1,"quote":"白细胞 12.0 10^9/L 3.5-9.5 H"},
        {"name":"血红蛋白","raw_value":"999","unit":"g/L","reference":"115-150","page":2,"quote":"血红蛋白 120 g/L 115-150"},
    ]}])
    result = await analyze_pages([(1,"合成报告\n白细胞 12.0 10^9/L 3.5-9.5 H"),(2,"血红蛋白 120 g/L 115-150")],model)
    assert result["items"][0]["comparison"] == "high"
    assert result["items"][0]["evidence_start"] >= 0
    assert result["items"][1]["status"] == "unverified"
    assert "诊断依据" in result["message"]


@pytest.mark.asyncio
async def test_missing_reference_is_not_filled_from_model_knowledge(fake_llm):
    from src.agents.reports.analysis import analyze_pages
    model=fake_llm([{"items":[{"name":"测试项","raw_value":"8","unit":"mg/L","reference":None,"page":1,"quote":"测试项 8 mg/L"}]}])
    item=(await analyze_pages([(1,"测试项 8 mg/L")],model))["items"][0]
    assert item["reference"] is None and item["comparison"] == "unknown"
    assert "参考范围" in item["note"]


@pytest.mark.asyncio
async def test_forged_reference_and_report_date_fail_closed(fake_llm):
    from src.agents.reports.analysis import analyze_pages
    model=fake_llm([{"items":[{"name":"测试项","raw_value":"8","unit":"mg/L","reference":"1-5","reported_at":"2026-11-01","page":1,"quote":"测试项 8 mg/L"}]}])
    item=(await analyze_pages([(1,"测试项 8 mg/L")],model))["items"][0]
    assert item["status"] == "unverified" and item["comparison"] == "unknown"


@pytest.mark.asyncio
async def test_report_parser_rejects_images_bad_pdf_and_size():
    from src.agents.reports.parsing import parse_report
    for name,data in [("bad.png",b"image"),("bad.pdf",b"notpdf"),("bad.txt",b"x"*1048577)]:
        with pytest.raises(ValueError):
            await parse_report(name,data)
    assert await parse_report("synthetic.txt","合成报告 测试项 8 mg/L".encode()) == [(1,"合成报告 测试项 8 mg/L")]


@pytest.mark.asyncio
async def test_pdf_real_parser_preserves_page_and_rejects_scanned_pdf():
    import io

    from pypdf import PdfWriter

    from src.agents.reports.parsing import parse_report
    from test.report_fixtures import synthetic_pdf
    document=synthetic_pdf([["SYNTHETIC ENGINEERING REPORT","WBC 12.0 10^9/L 3.5-9.5 H"],["Hb 120 g/L 115-150"]])
    pages=await parse_report("synthetic.pdf",document)
    assert len(pages) == 2 and "WBC 12.0" in pages[0][1] and "Hb 120" in pages[1][1]
    writer=PdfWriter()
    writer.add_blank_page(width=100,height=100)
    blank=io.BytesIO()
    writer.write(blank)
    with pytest.raises(ValueError,match="文本层"):
        await parse_report("scan.pdf",blank.getvalue())


@pytest.mark.asyncio
async def test_pdf_timeout_kills_and_reaps_child(monkeypatch):
    from types import SimpleNamespace

    from src.agents.reports import parsing
    class Process:
        pid=1
        returncode=None
        killed=False
        waited=False
        async def communicate(self,_):
            import asyncio
            await asyncio.sleep(10)
        def kill(self):
            self.killed=True
        async def wait(self):
            self.waited=True
            self.returncode=-1
    process=Process()
    async def create(*args,**kwargs):
        return process
    settings=parsing.get_settings().model_copy(update={"REPORT_PARSE_TIMEOUT_SECONDS":0.01})
    monkeypatch.setattr(parsing,"get_settings",lambda:settings)
    monkeypatch.setattr(parsing.asyncio,"create_subprocess_exec",create)
    monkeypatch.setattr(parsing.psutil,"Process",lambda _:SimpleNamespace(memory_info=lambda:SimpleNamespace(rss=1)))
    with pytest.raises(TimeoutError):
        await parsing.parse_report("fake.pdf",b"%PDF-1.4")
    assert process.killed and process.waited
