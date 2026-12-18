import asyncio
import json
import re
from decimal import Decimal
from uuid import UUID, uuid4

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from src.agents.knowledge.prescription_review import CheckResult, EvidenceItem, PrescriptionDrug, ReviewResult
from src.api.routers import prescriptions
from src.core.auth import Principal
from src.core.config import Settings
from src.core.deps import get_current_user
from src.infra.redis_cache import get_redis_client


class Database:
    def __init__(self):
        self.records = []
        self.commits = 0
        self.rollbacks = 0

    def add(self, row):
        row.id = len(self.records) + 1
        self.records.append(row)

    async def flush(self):
        await asyncio.sleep(0)

    async def commit(self):
        self.commits += 1

    async def rollback(self):
        self.rollbacks += 1


class ChangingReviewer:
    def __init__(self, initial):
        self.initial = initial
        self.calls = 0

    async def review(self, _question):
        self.calls += 1
        if self.calls == 1:
            return self.initial
        # 再审核会漏掉药品和全部风险，提交必须始终引用首份结果。
        return ReviewResult(status="passed", can_submit=True, blocking_reasons=[], checks=[], drugs=[PrescriptionDrug(name="错误的第二次药品")])


def app_with(result, redis, role="doctor"):
    app = FastAPI()
    app.include_router(prescriptions.router)
    database, reviewer = Database(), ChangingReviewer(result)
    app.dependency_overrides[get_current_user] = lambda: Principal("doctor-7", role, department_id=7)
    app.dependency_overrides[prescriptions.get_db] = lambda: database
    app.dependency_overrides[get_redis_client] = lambda: redis
    app.dependency_overrides[prescriptions.get_prescription_service] = lambda: reviewer
    return app, database, reviewer


def risk_result(*, blocking=False):
    interaction = CheckResult(
        check="interaction", status="risk", message="发现配伍风险",
        evidence=[EvidenceItem(detail="药甲和药乙存在风险", source="虚构测试", risk=True, blocking=blocking)],
        blocking_reasons=["药甲和药乙存在配伍禁忌"] if blocking else [],
    )
    return ReviewResult(
        status="risk" if blocking else "insufficient_data", can_submit=False,
        checks=[interaction], blocking_reasons=interaction.blocking_reasons,
        drugs=[PrescriptionDrug(name="药甲"), PrescriptionDrug(name="药乙")],
    )


async def review(client):
    response = await client.post("/api/v1/prescriptions/review", json={"question": "合成处方"})
    assert response.status_code == 200
    return response.json()


@pytest.mark.parametrize(("weight", "expected", "score"), [("30.5", "risk", 0.8), ("60.25", "passed", 0.1)])
async def test_review_decimal_weight_uses_weight_specific_dosage_rules(
    fake_redis, fake_llm, monkeypatch, weight, expected, score,
):
    from src.agents.knowledge.prescription_review import PrescriptionInput, TrustedCatalog

    parsed = PrescriptionInput.model_validate({
        "drugs": [{"name": "合成体重药", "dosage": "150mg", "frequency": "每日一次", "route": "口服",
                   "doses_per_day": Decimal("1")}],
        "patient_info": {"weight_kg": Decimal(weight), "allergies": []},
    })
    assert isinstance(parsed.patient_info.weight_kg, Decimal)
    model = fake_llm([parsed, {"risk_score": score, "reason": "合成体重分组规则评分"}])

    class Catalog:
        async def load(self, _names):
            return TrustedCatalog.model_validate({"drugs": [{
                "name": "合成体重药", "source": "虚构测试规则，不作临床建议", "aliases": [],
                "ingredients": ["合成成分"], "category": "合成类", "dosages": [
                    {"minimum": 50, "maximum": 100, "maximum_weight_kg": 40,
                     "unit": "mg", "frequency": "每日一次", "route": "口服"},
                    {"minimum": 100, "maximum": 200, "minimum_weight_kg": 41,
                     "unit": "mg", "frequency": "每日一次", "route": "口服"},
                ],
            }]})

    monkeypatch.setattr(prescriptions, "get_chat_model", lambda _kind: model)
    monkeypatch.setattr(prescriptions, "PostgresCatalog", Catalog)
    app, _db, _reviewer = app_with(risk_result(), fake_redis)
    app.dependency_overrides[prescriptions.get_prescription_service] = prescriptions.PrescriptionReviewService
    async with AsyncClient(transport=ASGITransport(app), base_url="http://test") as client:
        response = await client.post("/api/v1/prescriptions/review", json={"question": f"合成体重药审核，体重{weight}kg"})
    assert response.status_code == 200
    result = response.json()["result"]
    dosage = next(item for item in result["checks"] if item["check"] == "dosage")
    assert dosage["status"] == expected
    assert dosage["risk_score"] == score
    context = json.loads(model.inputs[1].split("\n", 1)[1])
    assert Decimal(str(context["patient_dose_context"]["weight_kg"])) == Decimal(weight)
    assert Decimal(str(context["drugs"][0]["doses_per_day"])) == 1
    model.assert_exhausted()


def submit_body(reviewed):
    return {"review_id": reviewed["review_id"], "acknowledged_risks": [item["id"] for item in reviewed["risks"]]}


async def test_review_snapshot_is_bound_to_doctor_with_configured_ttl(fake_redis, monkeypatch):
    monkeypatch.setattr(prescriptions, "get_settings", lambda: Settings(_env_file=None, PRESCRIPTION_REVIEW_TTL_SECONDS=67), raising=False)
    app, _database, _reviewer = app_with(risk_result(), fake_redis)
    async with AsyncClient(transport=ASGITransport(app), base_url="http://test") as client:
        reviewed = await review(client)

    assert UUID(reviewed["review_id"]).version == 4
    key = "prescription:review:" + reviewed["review_id"]
    stored = json.loads(await fake_redis.get(key))
    assert stored["doctor_id"] == "doctor-7"
    assert stored["result"] == reviewed["result"]
    assert stored["risks"] == reviewed["risks"]
    assert 65 <= await fake_redis.ttl(key) <= 67
    assert Settings(_env_file=None).PRESCRIPTION_REVIEW_TTL_SECONDS == 1800


async def test_submit_uses_exact_reviewed_drugs_and_risks_without_reaudit(fake_redis):
    app, database, reviewer = app_with(risk_result(), fake_redis)
    async with AsyncClient(transport=ASGITransport(app), base_url="http://test") as client:
        reviewed = await review(client)
        response = await client.post("/api/v1/prescriptions/submit", json=submit_body(reviewed))

    assert response.status_code == 200
    assert reviewer.calls == 1
    saved = database.records[0]
    assert saved.doctor_id == "doctor-7" and saved.review_id == reviewed["review_id"]
    assert saved.drugs == reviewed["result"]["drugs"]
    assert saved.risks == [{**item, "acknowledged": True} for item in reviewed["risks"]]
    assert database.commits == 1
    assert not await fake_redis.exists("prescription:review:" + reviewed["review_id"])


async def test_submit_rejects_stored_contraindication_without_reaudit(fake_redis):
    app, database, reviewer = app_with(risk_result(blocking=True), fake_redis)
    async with AsyncClient(transport=ASGITransport(app), base_url="http://test") as client:
        reviewed = await review(client)
        response = await client.post("/api/v1/prescriptions/submit", json=submit_body(reviewed))

    assert response.status_code == 409
    assert "删除对应药品" in response.json()["detail"]
    assert reviewer.calls == 1
    assert not database.records


@pytest.mark.parametrize("acknowledged", [[], ["invented:risk"], ["duplicate", "duplicate"]])
async def test_submit_requires_exact_risk_confirmation_and_preserves_review(fake_redis, acknowledged):
    app, database, _reviewer = app_with(risk_result(), fake_redis)
    async with AsyncClient(transport=ASGITransport(app), base_url="http://test") as client:
        reviewed = await review(client)
        denied = await client.post("/api/v1/prescriptions/submit", json={
            "review_id": reviewed["review_id"], "acknowledged_risks": acknowledged,
        })
        assert denied.status_code == 409
        assert "全部风险" in denied.json()["detail"]
        assert not database.records
        response = await client.post("/api/v1/prescriptions/submit", json=submit_body(reviewed))

    assert response.status_code == 200
    assert len(database.records) == 1


@pytest.mark.parametrize("expired", [False, True])
async def test_missing_or_expired_review_requires_reaudit(fake_redis, expired):
    app, database, reviewer = app_with(risk_result(), fake_redis)
    async with AsyncClient(transport=ASGITransport(app), base_url="http://test") as client:
        if expired:
            reviewed = await review(client)
            await fake_redis.expire("prescription:review:" + reviewed["review_id"], -1)
            body = submit_body(reviewed)
        else:
            body = {"review_id": str(uuid4()), "acknowledged_risks": []}
        before = reviewer.calls
        response = await client.post("/api/v1/prescriptions/submit", json=body)

    assert response.status_code == 409 and "重新审核" in response.json()["detail"]
    assert reviewer.calls == before
    assert not database.records


async def test_other_doctor_cannot_consume_review(fake_redis):
    app, database, reviewer = app_with(risk_result(), fake_redis)
    async with AsyncClient(transport=ASGITransport(app), base_url="http://test") as client:
        reviewed = await review(client)
        app.dependency_overrides[get_current_user] = lambda: Principal("other-doctor", "doctor", department_id=7)
        denied = await client.post("/api/v1/prescriptions/submit", json=submit_body(reviewed))
        assert denied.status_code == 403
        assert not database.records
        app.dependency_overrides[get_current_user] = lambda: Principal("doctor-7", "doctor", department_id=7)
        response = await client.post("/api/v1/prescriptions/submit", json=submit_body(reviewed))

    assert response.status_code == 200 and reviewer.calls == 1


async def test_concurrent_and_repeated_submission_saves_only_once(fake_redis, monkeypatch):
    app, database, _reviewer = app_with(risk_result(), fake_redis)
    async with AsyncClient(transport=ASGITransport(app), base_url="http://test") as client:
        reviewed = await review(client)
        # 两个请求都读到同一快照后才继续，验证原子消费。
        original_get = fake_redis.get
        arrived, both = 0, asyncio.Event()

        async def concurrent_get(key):
            nonlocal arrived
            value = await original_get(key)
            arrived += 1
            if arrived == 2:
                both.set()
            await asyncio.wait_for(both.wait(), 2)
            return value

        monkeypatch.setattr(fake_redis, "get", concurrent_get)
        responses = await asyncio.gather(*(
            client.post("/api/v1/prescriptions/submit", json=submit_body(reviewed)) for _ in range(2)
        ))
        monkeypatch.setattr(fake_redis, "get", original_get)
        duplicate = await client.post("/api/v1/prescriptions/submit", json=submit_body(reviewed))

    assert sorted(response.status_code for response in responses) == [200, 409]
    assert duplicate.status_code == 409
    assert len(database.records) == database.commits == 1


def test_risk_ids_bind_type_and_content_and_deduplicate_identical_risks():
    result = risk_result()
    original = prescriptions._risk_items(result)[0]
    result.checks[0].evidence.insert(0, EvidenceItem(detail="另一条风险", source="虚构测试", risk=True))
    result.checks[0].evidence.append(result.checks[0].evidence[-1].model_copy())
    items = prescriptions._risk_items(result)

    assert re.fullmatch(r"interaction:[0-9a-f]{12}", original.id)
    assert len(items) == len({item.id for item in items}) == 2
    assert items[1].id == original.id
    assert items[0].id != original.id
    result.checks[0].check = "dosage"
    assert prescriptions._risk_items(result)[1].id != original.id


async def test_snapshot_response_and_submission_redact_all_patient_identifiers(fake_redis):
    result = risk_result()
    result.checks[0].evidence[0].detail = "患者 13812345678 身份证 11010519491231002X 需确认"
    result.checks[0].evidence[0].source = "联系 138-1234-5678"
    result.checks[0].risk_reason = "13812345678"
    result.checks[0].message = "11010519491231002X"
    app, database, _reviewer = app_with(result, fake_redis)
    async with AsyncClient(transport=ASGITransport(app), base_url="http://test") as client:
        reviewed = await review(client)
        stored = await fake_redis.get("prescription:review:" + reviewed["review_id"])
        response = await client.post("/api/v1/prescriptions/submit", json=submit_body(reviewed))

    assert response.status_code == 200
    rendered = str(reviewed) + str(stored) + str(database.records[0].risks)
    assert all(value not in rendered for value in ["13812345678", "11010519491231002X", "138-1234-5678"])


async def test_review_rejects_identifiers_misclassified_as_drug_fields_before_caching(fake_redis):
    result = risk_result()
    result.drugs[0].dosage = "13812345678"
    app, database, _reviewer = app_with(result, fake_redis)
    async with AsyncClient(transport=ASGITransport(app), base_url="http://test") as client:
        response = await client.post("/api/v1/prescriptions/review", json={"question": "合成处方"})

    assert response.status_code == 409
    assert await fake_redis.keys("prescription:review:*") == []
    assert not database.records


async def test_only_doctors_can_review_or_submit_and_text_is_not_accepted_on_submit(fake_redis):
    app, database, _reviewer = app_with(risk_result(), fake_redis, role="patient")
    async with AsyncClient(transport=ASGITransport(app), base_url="http://test") as client:
        denied = await client.post("/api/v1/prescriptions/review", json={"question": "合成处方"})
        assert denied.status_code == 403
        denied_submit = await client.post("/api/v1/prescriptions/submit", json={"review_id": str(uuid4())})
        assert denied_submit.status_code == 403
        invalid = await client.post("/api/v1/prescriptions/submit", json={"question": "合成处方"})
        assert invalid.status_code == 422
    assert not database.records


async def test_duplicate_real_risk_ids_cannot_replace_explicit_confirmation(fake_redis):
    app, database, _reviewer = app_with(risk_result(), fake_redis)
    async with AsyncClient(transport=ASGITransport(app), base_url="http://test") as client:
        reviewed = await review(client)
        body = submit_body(reviewed)
        body["acknowledged_risks"] *= 2
        denied = await client.post("/api/v1/prescriptions/submit", json=body)
        assert denied.status_code == 409
        assert not database.records
        assert await fake_redis.exists("prescription:review:" + reviewed["review_id"])


@pytest.mark.parametrize("status", ["passed", "execution_failed"])
async def test_stored_pass_and_execution_failure_preserve_submission_policy(fake_redis, status):
    result = ReviewResult(status=status, can_submit=status == "passed", blocking_reasons=[], checks=[], drugs=[PrescriptionDrug(name="药甲")])
    app, database, reviewer = app_with(result, fake_redis)
    async with AsyncClient(transport=ASGITransport(app), base_url="http://test") as client:
        reviewed = await review(client)
        response = await client.post("/api/v1/prescriptions/submit", json=submit_body(reviewed))

    assert response.status_code == (200 if status == "passed" else 409)
    assert len(database.records) == (1 if status == "passed" else 0)
    assert reviewer.calls == 1


async def test_blocking_reasons_are_redacted_in_entire_cached_result(fake_redis):
    result = risk_result(blocking=True)
    result.blocking_reasons = ["患者 13812345678，11010519491231002X"]
    result.checks[0].blocking_reasons = ["联系 138 1234 5678"]
    app, _database, _reviewer = app_with(result, fake_redis)
    async with AsyncClient(transport=ASGITransport(app), base_url="http://test") as client:
        reviewed = await review(client)

    stored = await fake_redis.get("prescription:review:" + reviewed["review_id"])
    rendered = str(reviewed) + str(stored)
    assert all(value not in rendered for value in ["13812345678", "11010519491231002X", "138 1234 5678"])
    assert reviewed["result"]["blocking_reasons"]


async def test_database_failure_rolls_back_and_cannot_reuse_consumed_review(fake_redis, monkeypatch):
    app, database, _reviewer = app_with(risk_result(), fake_redis)

    async def failed_flush():
        raise RuntimeError("SELECT private/path patient 13812345678")

    monkeypatch.setattr(database, "flush", failed_flush)
    async with AsyncClient(transport=ASGITransport(app), base_url="http://test") as client:
        reviewed = await review(client)
        failed = await client.post("/api/v1/prescriptions/submit", json=submit_body(reviewed))
        retried = await client.post("/api/v1/prescriptions/submit", json=submit_body(reviewed))

    assert failed.status_code == 503
    assert all(value not in failed.text for value in ["SELECT", "private/path", "13812345678"])
    assert database.rollbacks == 1 and database.commits == 0
    assert retried.status_code == 409


@pytest.mark.parametrize("operation", ["set", "get", "getdel"])
async def test_redis_failures_return_generic_error_without_persisting_submission(fake_redis, monkeypatch, operation):
    app, database, _reviewer = app_with(risk_result(), fake_redis)

    async def broken(*_args, **_kwargs):
        raise ConnectionError("private/path patient 13812345678")

    async with AsyncClient(transport=ASGITransport(app), base_url="http://test") as client:
        if operation == "set":
            monkeypatch.setattr(fake_redis, operation, broken)
            failed = await client.post("/api/v1/prescriptions/review", json={"question": "合成处方"})
        else:
            reviewed = await review(client)
            monkeypatch.setattr(fake_redis, operation, broken)
            failed = await client.post("/api/v1/prescriptions/submit", json=submit_body(reviewed))

    assert failed.status_code == 503
    assert failed.json() == {"detail": "处方服务暂时不可用，请稍后重试"}
    assert not database.records
