import asyncio

import pytest

from src.agents.knowledge import prescription_review as review


@pytest.mark.asyncio
async def test_four_rules_preserve_confirmed_risks_and_missing_data(fake_llm):
    class Catalog:
        async def load(self, names):
            assert names == ["测试甲", "测试乙"]
            return review.TrustedCatalog.model_validate({"drugs": [
                {"name": "测试甲", "source": "虚构测试数据", "aliases": ["测试别名"], "category": "测试类",
                 "ingredients": ["测试成分"], "dosages": [
                     {"unit": "mg", "frequency": "每日1次", "route": "口服", "minimum": 2, "maximum": 5},
                 ]},
                {"name": "测试乙", "source": "虚构测试数据", "aliases": [], "category": "测试类", "ingredients": []},
            ]})

    model = fake_llm([{
        "drugs": [
            {"name": "测试甲", "dosage": "3 mg", "frequency": "每日1次", "route": "口服"},
            {"name": "测试乙", "dosage": "3 ml", "frequency": "每日1次", "route": "口服"},
        ],
        "patient_info": {"allergies": ["测试成分"]},
    }])
    result = await review.review_prescription_result("虚构处方", model, Catalog())
    checks = {item.check: item for item in result.checks}
    assert set(checks) == {"dosage", "interaction", "allergy", "duplicate"}
    assert checks["duplicate"].status == "risk" and any("测试类" in e.detail for e in checks["duplicate"].evidence)
    assert checks["allergy"].status == "risk" and any("成分" in e.detail for e in checks["allergy"].evidence)
    assert checks["interaction"].status == checks["dosage"].status == "insufficient_data"
    assert result.can_submit is False
    assert "数据未接入" in checks["interaction"].message


@pytest.mark.asyncio
async def test_catalog_failures_do_not_hide_confirmed_same_name_risk(fake_llm):
    class Broken:
        async def load(self, names):
            raise TimeoutError("private storage")

    model = fake_llm([{"drugs": [{"name": "测试甲"}, {"name": "测试甲"}], "patient_info": {}}])
    result = await asyncio.wait_for(review.review_prescription_result("测试处方", model, Broken()), timeout=1)
    assert result.can_submit is False
    assert {item.status for item in result.checks} == {"risk", "execution_failed"}
    assert "private storage" not in result.model_dump_json()


@pytest.mark.asyncio
async def test_dosage_llm_score_is_supplementary_and_cannot_downgrade_rule_risk(fake_llm):
    class Catalog:
        async def load(self, _names):
            return review.TrustedCatalog.model_validate({"drugs": [{
                "name": "测试甲", "source": "虚构测试说明书", "aliases": [], "category": "测试类",
                "ingredients": [], "dosages": [{
                    "unit": "mg", "frequency": "每日1次", "route": "口服", "minimum": 2, "maximum": 5,
                }],
            }]})

    model = fake_llm([
        {"drugs": [{"name": "测试甲", "dosage": "20 mg", "frequency": "每日1次", "route": "口服"}],
         "patient_info": {"allergies": []}},
        {"risk_score": 0.0, "reason": "建议剂量正常"},
    ])

    result = await review.review_prescription_result("虚构处方", model, Catalog())

    dosage = next(item for item in result.checks if item.check == "dosage")
    assert dosage.status == "risk"
    assert dosage.risk_score == 0.0
    assert dosage.risk_reason == "建议剂量正常"
    model.assert_exhausted()


@pytest.mark.asyncio
async def test_postgres_catalog_reads_label_dosage_text(monkeypatch):
    from src.agents.knowledge.prescription_review import PostgresCatalog
    from src.infra import database

    class Rules:
        async def load(self, _names):
            return review.TrustedCatalog.model_validate({"drugs": [{
                "name": "测试甲", "source": "结构化规则", "dosages": [],
            }]})

    class Rows:
        def all(self):
            return [("测试甲", "每日一次，每次 3 mg")]

    class Session:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return False

        async def execute(self, statement):
            assert "drug_details" in str(statement)
            return Rows()

    monkeypatch.setattr(database, "AsyncSessionLocal", Session)

    trusted = await PostgresCatalog(Rules()).load(["测试甲"])

    assert trusted.drugs[0].provenance["postgres_usage_dosage"] == "每日一次，每次 3 mg"


@pytest.mark.asyncio
async def test_postgres_catalog_without_label_cannot_mark_dose_passed():
    ref = review.TrustedDrug.model_validate({
        "name": "测试甲", "source": "虚构规则", "dosages": [{
            "unit": "mg", "frequency": "每日1次", "route": "口服", "minimum": 2, "maximum": 5,
        }],
    })

    result = await review.check_dosage(
        [review.PrescriptionDrug(name="测试甲", dosage="3 mg", frequency="每日1次", route="口服")],
        [ref], require_postgres_label=True,
    )

    assert result.status == "insufficient_data"
