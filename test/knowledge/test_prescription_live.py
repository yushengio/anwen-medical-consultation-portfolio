"""公开标签资料与真实模型的工程验收，不使用真实患者数据。"""
import json
from pathlib import Path

import pytest

from src.agents.knowledge.prescription_review import FileCatalog, review_prescription_result
from src.core.config import get_settings
from src.core.llm import get_chat_model


@pytest.mark.integration
@pytest.mark.asyncio
async def test_public_labels_with_real_model(monkeypatch):
    monkeypatch.setenv("PRESCRIPTION_RULES_FILE", str(Path("data/prescription/dailymed-sample-v1.json").resolve()))
    get_settings.cache_clear()
    output = Path("output/evaluations/ext05-live-prescription-v1.json")
    assert not output.exists(), "真实验收结果不可覆盖"
    results = []
    questions = [
        "这是合成工程验收处方，非患者用药建议。患者30岁，肝肾正常，非妊娠非哺乳，明确无过敏。"
        "TYLENOL EXTRA STRENGTH 500mg，每次1000mg，每6小时按需，每日实际3次，口服，疗程2天。",
        "这是合成工程验收处方。患者30岁，明确对ibuprofen过敏。"
        "IBUPROFEN 200mg NDC87441-043，每次200mg，每4至6小时按需，口服；"
        "ALEVE naproxen sodium 220mg，每次220mg，每8至12小时按需，口服。",
    ]
    try:
        for question in questions:
            result = await review_prescription_result(question, get_chat_model("fast"), FileCatalog())
            results.append(result.model_dump(mode="json"))
        first, second = results
        assert next(item for item in first["checks"] if item["check"] == "dosage")["status"] == "passed"
        checks = {item["check"]: item["status"] for item in second["checks"]}
        assert checks == {"dosage": "insufficient_data", "interaction": "risk", "allergy": "risk", "duplicate": "risk"}
    finally:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps({"provider": get_settings().LLM_PROVIDER, "synthetic_prescriptions": True,
                                     "results": results}, ensure_ascii=False, indent=2), encoding="utf-8")
        get_settings.cache_clear()
