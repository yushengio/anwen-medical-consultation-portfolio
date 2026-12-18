import pytest

from src.agents.knowledge import prescription_review as review


def catalog(**changes):
    entry = {"name": "合成条件药", "source": "明确标注的虚构测试", "aliases": [], "ingredients": ["合成成分"],
             "category": "合成类", "dosages": [{"minimum": 200, "maximum": 400, "unit": "mg", "frequency": "按需",
             "route": "口服", "minimum_age": 12, "maximum_daily": 1200,
             "required_conditions": {"renal_status": "normal", "hepatic_status": "normal", "pregnant": False}}]}
    entry.update(changes)
    return review.TrustedCatalog.model_validate({"drugs": [entry]})


@pytest.mark.asyncio
@pytest.mark.parametrize("patient,drug,expected", [
    ({}, {}, "insufficient_data"),
    ({"age": 8}, {}, "insufficient_data"),
    ({"age": 30,"renal_status":"normal","hepatic_status":"normal","pregnant":False}, {"doses_per_day":3}, "passed"),
    ({"age": 30,"renal_status":"normal","hepatic_status":"normal","pregnant":False}, {"doses_per_day":4}, "risk"),
    ({"age": 30,"renal_status":"impaired","hepatic_status":"normal","pregnant":False}, {"doses_per_day":3}, "insufficient_data"),
])
async def test_dose_requires_applicable_patient_and_daily_conditions(fake_llm, patient, drug, expected):
    class Catalog:
        async def load(self, _):
            return catalog()
    model = fake_llm([{"drugs":[{"name":"合成条件药","dosage":"0.4 g","frequency":"按需","route":"口服",**drug}],
                       "patient_info":{"allergies":[], **patient}}])
    result = await review.review_prescription_result("合成", model, Catalog())
    assert next(check for check in result.checks if check.check == "dosage").status == expected


@pytest.mark.asyncio
async def test_overlapping_conflicting_dose_rules_remain_conflict(fake_llm):
    rules = catalog().drugs[0].dosages
    other = rules[0].model_copy(update={"maximum": 300})
    class Catalog:
        async def load(self, _):
            return catalog(dosages=[*rules,other])
    model = fake_llm([{"drugs":[{"name":"合成条件药","dosage":"400mg","frequency":"按需","route":"口服","doses_per_day":3}],
        "patient_info":{"allergies":[],"age":30,"renal_status":"normal","hepatic_status":"normal","pregnant":False}}])
    result = await review.review_prescription_result("合成",model,Catalog())
    assert result.status == "conflict" and not result.can_submit


@pytest.mark.asyncio
async def test_interaction_warning_not_misrepresented_as_contraindication():
    trusted = review.TrustedCatalog.model_validate({"interactions":[{
        "pair":["合成甲","合成乙"],"status":"warning","source":"合成风险警示","detail":"有出血风险，须人工审核"}]})
    result = await review.check_interaction([review.PrescriptionDrug(name=name) for name in ["合成甲","合成乙"]],
                                          [None,None],trusted)
    assert result.status == "risk" and "禁忌" not in result.message
    assert not result.blocking_reasons
    assert "出血" in result.evidence[0].detail


@pytest.mark.asyncio
async def test_interaction_contraindication_produces_submission_blocker():
    trusted = review.TrustedCatalog.model_validate({"interactions":[{
        "pair":["合成甲","合成乙"],"status":"contraindicated","source":"合成禁忌","detail":"不得合用"}]})

    result = await review.check_interaction(
        [review.PrescriptionDrug(name=name) for name in ["合成甲", "合成乙"]], [None, None], trusted,
    )

    assert result.blocking_reasons and "配伍禁忌" in result.blocking_reasons[0]


@pytest.mark.asyncio
async def test_public_fact_catalog_import_is_versioned_and_does_not_overwrite(tmp_path):
    from pathlib import Path

    from scripts.import_prescription_catalog import run, validate_catalog
    source = Path("data/prescription/dailymed-sample-v1.json")
    target = tmp_path / "catalog.json"
    result = await run(source, target)
    assert result["drugs"] == 3 and result["expert_reviewed"] is False
    assert validate_catalog(target.read_bytes()).version != "legacy"
    with pytest.raises(FileExistsError):
        await run(source, target)
    raw = source.read_text(encoding="utf-8").replace('"publisher":', '"unknown_field":')
    with pytest.raises(ValueError):
        validate_catalog(raw.encode())
