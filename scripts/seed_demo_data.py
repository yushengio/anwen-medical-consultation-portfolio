"""生成可重复重建的虚构演示患者与问诊记录。"""

from __future__ import annotations

import random
from datetime import datetime, timedelta

import psycopg2
from psycopg2.extras import execute_values

from src.core.config import get_settings

RANDOM_SEED = 20261128
DEMO_PATIENTS = (
    (1, "演示患者甲", "男", 58, "青霉素", ("高血压", "糖尿病")),
    (2, "演示患者乙", "女", 32, "无", ()),
    (3, "演示患者丙", "女", 6, "头孢类", ("支气管哮喘",)),
)


def _recent_weekday(rng: random.Random, now: datetime) -> datetime:
    """在过去 90 天内抽样，工作日概率高于周末。"""
    while True:
        value = now - timedelta(
            days=rng.randrange(90),
            hours=rng.randrange(24),
            minutes=rng.randrange(60),
            seconds=rng.randrange(60),
        )
        if value.weekday() < 5 or rng.random() < 0.2:
            return value


def plan_status_and_urgency(rng: random.Random, count: int) -> list[tuple[str, str]]:
    """急症两字段绑定，其余记录独立打乱状态和紧急程度，保留精确配额。"""
    emergency_count = count * 5 // 100
    booked_count = count * 70 // 100
    urgent_count = count * 13 // 100
    statuses = ["booked"] * booked_count + ["declined"] * (count - emergency_count - booked_count)
    urgencies = ["urgent"] * urgent_count + ["normal"] * (count - emergency_count - urgent_count)
    rng.shuffle(statuses)
    rng.shuffle(urgencies)
    plan = list(zip(statuses, urgencies)) + [("emergency", "emergency")] * emergency_count
    rng.shuffle(plan)
    return plan


def seed_demo_data() -> None:
    settings = get_settings()
    rng = random.Random(RANDOM_SEED)
    now = datetime.now()

    with psycopg2.connect(
        host=settings.DB_HOST,
        port=settings.DB_PORT,
        user=settings.DB_USER,
        password=settings.DB_PASSWORD,
        dbname=settings.DB_NAME,
    ) as connection:
        with connection.cursor() as cursor:
            cursor.execute("SELECT name FROM diseases WHERE name IN ('高血压', '糖尿病', '支气管哮喘')")
            existing_diseases = {name for (name,) in cursor.fetchall()}
            expected_diseases = {name for patient in DEMO_PATIENTS for name in patient[5]}
            missing = expected_diseases - existing_diseases
            if missing:
                raise RuntimeError(f"疾病表缺少演示患者病史对应的疾病：{', '.join(sorted(missing))}")

            cursor.execute("DELETE FROM consultations WHERE session_id LIKE 'seed-%'")
            cursor.execute(
                "DELETE FROM patients WHERE name IN ('演示患者甲', '演示患者乙', '演示患者丙') "
                "OR name LIKE '演示随机患者%'"
            )

            for patient_id, name, gender, age, allergy, history in DEMO_PATIENTS:
                cursor.execute("SELECT name FROM patients WHERE id = %s", (patient_id,))
                occupied = cursor.fetchone()
                if occupied:
                    raise RuntimeError(f"演示患者 ID {patient_id} 已被非演示档案占用")
                cursor.execute(
                    """INSERT INTO patients (id, name, gender, age, allergy_history, medical_history)
                       VALUES (%s, %s, %s, %s, %s, %s)""",
                    (patient_id, name, gender, age, allergy, ",".join(history) or "无"),
                )
            cursor.execute(
                "SELECT setval(pg_get_serial_sequence('patients', 'id'), (SELECT max(id) FROM patients), true)"
            )

            # 已删除旧批次后，重新生成固定 200 个随机患者。
            random_patients = []
            for index in range(1, 201):
                gender = rng.choice(("男", "女"))
                age = rng.randint(18, 85)
                phone = "199" + f"{rng.randrange(100_000_000):08d}"
                name = f"演示随机患者{index:04d}"
                cursor.execute(
                    """INSERT INTO patients (name, gender, age, phone, id_card, allergy_history, medical_history)
                       VALUES (%s, %s, %s, %s, %s, %s, %s) RETURNING id""",
                    (name, gender, age, phone, "110***********1234", "无", "无"),
                )
                random_patients.append(cursor.fetchone()[0])

            cursor.execute(
                "SELECT id, name, department_id FROM diseases WHERE department_id IS NOT NULL ORDER BY id"
            )
            diseases = cursor.fetchall()
            if not diseases:
                raise RuntimeError("没有带真实科室的疾病数据，无法生成演示问诊")

            status_urgencies = plan_status_and_urgency(rng, 2000)
            consultations = []
            for index, (status, urgency) in enumerate(status_urgencies):
                disease_id, diagnosis, department_id = rng.choice(diseases)
                patient_id = random_patients[index % len(random_patients)]
                created_at = _recent_weekday(rng, now)
                session_id = f"seed-{index + 1:04d}"
                consultations.append(
                    (
                        patient_id,
                        department_id,
                        f"近期不适，症状与{diagnosis}相关",
                        diagnosis,
                        urgency,
                        status,
                        session_id,
                        created_at,
                        created_at,
                    )
                )

            execute_values(
                cursor,
                """INSERT INTO consultations
                   (patient_id, department_id, chief_complaint, diagnosis, urgency_level, status, session_id, created_at, updated_at)
                   VALUES %s""",
                consultations,
                page_size=500,
            )
            cursor.execute(
                "SELECT setval(pg_get_serial_sequence('patients', 'id'), (SELECT max(id) FROM patients), true)"
            )
            cursor.execute("SELECT count(*) FROM patients")
            patient_count = cursor.fetchone()[0]
            cursor.execute("SELECT count(*) FROM consultations WHERE session_id LIKE 'seed-%'")
            consultation_count = cursor.fetchone()[0]

    print("实体类型 | 数量")
    print(f"patients | {patient_count}")
    print(f"seed consultations | {consultation_count}")


if __name__ == "__main__":
    seed_demo_data()
