"""仅用于离线流程评测的合成模型、图谱及存储；不衡量医学准确性。"""

import re
from types import SimpleNamespace

from langchain_core.runnables import RunnableLambda

from src.agents.inquiry.ports import Appointment
from src.agents.inquiry.rules import symptom_match_confidence
from src.agents.inquiry.state import CandidateDisease, PatientContext

GRAPH = [
    ("感冒", "呼吸内科", ["流涕", "鼻塞", "咽痛", "喷嚏"]),
    ("胃炎", "消化内科", ["腹痛", "反酸", "嗳气"]),
    ("偏头痛", "神经内科", ["头痛", "畏光", "恶心"]),
    ("急性胃肠炎", "消化内科", ["腹泻", "稀便", "脐周痛"]),
    ("支气管炎", "呼吸内科", ["咳嗽", "咳痰", "喉咙痒"]),
    ("发热待查", "呼吸内科", ["发热", "乏力", "肌肉酸痛"]),
    ("接触性皮炎", "皮肤科", ["皮疹", "瘙痒", "皮肤发红"]),
    ("失眠", "神经内科", ["入睡困难", "早醒", "睡眠浅"]),
    ("眩晕", "神经内科", ["头晕", "天旋地转", "站立不稳"]),
    ("腰肌劳损", "骨科", ["腰痛", "弯腰加重", "腰部酸胀"]),
    ("心肺症状待查", "心内科", ["胸痛", "呼吸困难", "出汗"]),
]
KNOWN = {symptom for _, _, symptoms in GRAPH for symptom in symptoms} | {"呕吐", "偏瘫", "惊厥"}


class ScenarioModel:
    """按输入文本提供受控结构化输出；不读取案例期望结果。"""

    def __init__(self):
        self.text = ""
        self.pending = []
        self.calls = []

    def with_structured_output(self, schema, **kwargs):
        def reply(prompt):
            self.calls.append({"schema": schema.__name__, "prompt": str(prompt)})
            found = [symptom for symptom in sorted(KNOWN | {"虚构症状Z"}) if symptom in self.text]
            kind = schema.__name__
            if kind == "EmergencyCheck":
                value = {"is_emergency": False}
            elif kind == "SymptomsOutput":
                value = {"symptoms": found}
            elif kind == "HumanizedSymptoms":
                value = {"symptoms": []}
            elif kind == "BriefExplanation":
                value = {"explanation": "请携症状记录到医院进一步评估。"}
            elif kind == "AnswerParse":
                confirmed = self.pending if self.text.strip() == "有" else [x for x in found if x in self.pending]
                value = {"confirmed": confirmed, "new_symptoms": [x for x in found if x not in self.pending]}
            elif kind == "BookingDecision":
                value = {"intent": "no"}
            elif kind == "PrescriptionInput":
                drugs = []
                for name, dosage in re.findall(r"(TYLENOL EXTRA STRENGTH 500mg|IBUPROFEN 200mg NDC87441-043|ALEVE naproxen sodium 220mg)用量(\d+)mg", self.text):
                    frequency = "每6小时按需" if name.startswith("TYLENOL") else "每4至6小时按需" if name.startswith("IBUPROFEN") else "每8至12小时按需"
                    drugs.append({"name": name, "dosage": dosage + "mg", "route": "口服", "frequency": frequency,
                                  "doses_per_day": 1, "duration_days": 1})
                value = {"drugs": drugs, "patient_info": {"age": 30, "weight_kg": 60,
                         "allergies": ["acetaminophen"] if "acetaminophen过敏" in self.text else [],
                         "hepatic_status": "normal", "renal_status": "normal", "pregnant": False, "breastfeeding": False}}
            elif kind == "DosageRiskAssessment":
                value = {"risk_score": 0.5, "reason": "离线流程替身评分"}
            elif kind == "ExtractedReport":
                value = {"items": [{"name": "白细胞", "raw_value": "12.0", "unit": "10^9/L", "reference": "3.5-9.5",
                                     "page": 1, "quote": "白细胞 12.0 10^9/L 3.5-9.5 H", "flag": "H"}]}
            elif kind == "SQLPlan":
                sql = "SELECT d.name, COUNT(*) AS total FROM consultations c JOIN departments d ON c.department_id=d.id GROUP BY d.name"
                if "按周" in self.text:
                    sql = "SELECT DATE_TRUNC('week', created_at) AS week, COUNT(*) AS total FROM consultations GROUP BY DATE_TRUNC('week', created_at)"
                value = {"sql": sql}
            elif kind == "CypherPlan":
                value = {"cypher": "MATCH (d:Disease)-[:HAS_SYMPTOM]->(s:Symptom) WHERE d.name=$name RETURN s.name AS symptom LIMIT 10", "params": {"name": "感冒"}}
            elif kind == "CitedAnswer":
                answer = "菌斑性龈炎可表现为牙龈出血。"
                if "孕妇" in self.text:
                    answer = "复方三七补血胶囊范本规定孕妇禁用。"
                elif "感冒" in self.text:
                    answer = "感冒可表现为流涕。"
                value = {"claims": [{"text": answer, "citations": [1]}]}
            elif kind == "GroundingAudit":
                value = {"is_grounded": True, "unsupported_claims": [], "confidence": 1.0}
            elif kind == "QueryRewrite":
                value = {"queries": [self.text]}
            else:
                raise AssertionError(f"未定义的离线模型协议：{kind}")
            return schema.model_validate(value)
        return RunnableLambda(reply)


class MemoryGraph:
    async def match_symptoms(self, names):
        return [name for name in names if name in KNOWN], [name for name in names if name not in KNOWN]

    async def query_candidates(self, confirmed, top_k=5):
        result = []
        for name, department, symptoms in GRAPH:
            matched = sorted(set(confirmed) & set(symptoms))
            if matched:
                score = symptom_match_confidence(matched, symptoms)
                result.append(CandidateDisease(name=name, department=department, all_symptoms=symptoms,
                                               matched_symptoms=matched, base_confidence=score, confidence=score))
        return sorted(result, key=lambda value: (-value.base_confidence, value.name))[:top_k]


class MemoryConsultations:
    def __init__(self):
        self.records = {}

    async def load_patient_context(self, patient_id):
        return PatientContext(patient_id=patient_id)

    async def create(self, record):
        key = len(self.records) + 1
        self.records[key] = {"status": record.status, "record": record}
        return key

    async def update_status(self, consultation_id, status, **kwargs):
        self.records[consultation_id].update(status=status, **kwargs)


class MemoryAppointment:
    async def book(self, result):
        return Appointment("EVAL-SYNTHETIC", result.department, "合成医生", "2026-12-11", "08:00", 0, 1)


async def nearest(names, threshold):
    return {}, names


def inquiry_deps(redis):
    from src.agents.inquiry.session_store import InquirySessionStore

    model = ScenarioModel()
    return SimpleNamespace(llm_fast=model, llm_strong=model, graph_repo=MemoryGraph(),
                           symptom_index=SimpleNamespace(nearest=nearest), consultation_repo=MemoryConsultations(),
                           appointment_service=MemoryAppointment(), session_store=InquirySessionStore(redis),
                           settings=SimpleNamespace(INQUIRY_MAX_ROUNDS=10, INQUIRY_MAX_ASK_PER_ROUND=3,
                                                    SYMPTOM_SIMILARITY_THRESHOLD=0.85))


class MemorySQL:
    def __init__(self):
        self.bind = self
        self.statements = []
        self.rows = []

    def connect(self):
        return self

    def begin(self):
        return self

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False

    async def execute(self, statement, params=None):
        sql = str(statement)
        self.statements.append(sql)
        if sql.startswith("SELECT"):
            self.rows = [{"week": "2026-12-07", "total": 3}] if "DATE_TRUNC" in sql else [{"name": "合成内科", "total": 3}]
        return self

    def mappings(self):
        return self

    def all(self):
        return self.rows


class MemoryNeo4j:
    def session(self, **kwargs):
        return self

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False

    async def execute_read(self, callback):
        return await callback(self)

    async def run(self, statement, **kwargs):
        return self

    async def data(self):
        return [{"symptom": "流涕"}]
