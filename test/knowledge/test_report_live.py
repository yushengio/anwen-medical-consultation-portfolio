import json
from pathlib import Path

import pytest

from src.agents.reports.analysis import analyze_pages
from src.agents.reports.parsing import parse_report
from src.core.llm import get_chat_model
from test.report_fixtures import synthetic_pdf


@pytest.mark.integration
@pytest.mark.asyncio
async def test_real_model_with_synthetic_pdf():
    output=Path("output/evaluations/ext07-synthetic-pdf-live-v1.json")
    assert not output.exists()
    document=synthetic_pdf([["SYNTHETIC ENGINEERING REPORT - NOT A PATIENT", "WBC 12.0 10^9/L 3.5-9.5 H", "Hb 120 g/L 115-150"]])
    pages=await parse_report("synthetic.pdf",document)
    result=await analyze_pages(pages,get_chat_model("fast"))
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    assert {item["name"]:item["comparison"] for item in result["items"]} == {"WBC":"high","Hb":"within"}
    assert all(item["status"] == "verified" for item in result["items"])
