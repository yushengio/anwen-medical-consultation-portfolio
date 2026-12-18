from __future__ import annotations

from loguru import logger
from neo4j import AsyncDriver

from src.agents.inquiry.state import CandidateDisease


class Neo4jGraphRepo:
    def __init__(self, driver: AsyncDriver):
        self.driver = driver

    async def match_symptoms(self, names: list[str]) -> tuple[list[str], list[str]]:
        if not names:
            return [], []
        async with self.driver.session() as session:
            result = await session.run(
                "MATCH (s:Symptom) WHERE s.name IN $names RETURN s.name AS name",
                names=names,
            )
            matches = {record["name"] for record in await result.data()}
        return [name for name in names if name in matches], [name for name in names if name not in matches]

    async def query_candidates(
        self, confirmed: list[str], top_k: int = 5
    ) -> list[CandidateDisease]:
        candidates = await query_candidate_diseases(confirmed, self.driver, top_k)
        return await enrich_candidate_details(candidates, self.driver)


async def query_candidate_diseases(
    confirmed_symptoms: list[str],
    neo4j_driver: AsyncDriver,
    top_k: int = 5,
) -> list[CandidateDisease]:
    """
    根据已确认症状列表，从 Neo4j 查询候选疾病。
    按命中症状数除以疾病症状总数降序排列，取 Top K。
    """
    if not confirmed_symptoms:
        return []

    cypher = """
    MATCH (d:Disease)-[:HAS_SYMPTOM]->(s:Symptom)
    WHERE s.name IN $confirmed_symptoms
    WITH d, collect(DISTINCT s.name) AS matched_symptoms
    WITH d, matched_symptoms, size(matched_symptoms) AS matched_count
    MATCH (d)-[:HAS_SYMPTOM]->(all_s:Symptom)
    WITH d, matched_symptoms, matched_count, collect(DISTINCT all_s.name) AS all_symptoms
    WITH d, matched_symptoms, matched_count, all_symptoms,
         toFloat(matched_count) / size(all_symptoms) AS base_confidence
    ORDER BY base_confidence DESC, d.name ASC
    LIMIT $top_k
    RETURN
        d.name AS disease,
        matched_symptoms,
        matched_count,
        all_symptoms,
        d.easy_get AS easy_get,
        base_confidence
    """

    async with neo4j_driver.session() as session:
        result = await session.run(
            cypher,
            confirmed_symptoms=confirmed_symptoms,
            top_k=top_k,
        )
        records = await result.data()

    candidates = []
    for r in records:
        candidates.append(CandidateDisease(
            name=r["disease"],
            base_confidence=round(r["base_confidence"], 4),
            confidence=round(r["base_confidence"], 4),  # 初始值，后续加权调整
            matched_symptoms=r["matched_symptoms"],
            all_symptoms=r["all_symptoms"],
            department="",
            checks=[],
            complications=[],
            easy_get=r.get("easy_get") or "",
        ))

    logger.debug(f"Neo4j 候选疾病: {[c.name for c in candidates]}")
    return candidates


async def enrich_candidate_details(
    candidates: list[CandidateDisease],
    neo4j_driver: AsyncDriver,
) -> list[CandidateDisease]:
    """
    补充候选疾病的完整信息：全部症状、建议科室、建议检查、并发症。
    在首次查到候选疾病后调用一次，后续轮次复用缓存在 state 里的数据。
    """
    if not candidates:
        return candidates

    disease_names = [c.name for c in candidates]

    # 查全部症状
    symptoms_cypher = """
    MATCH (d:Disease)-[:HAS_SYMPTOM]->(s:Symptom)
    WHERE d.name IN $names
    RETURN d.name AS disease, collect(s.name) AS symptoms
    """
    easy_get_cypher = """
    MATCH (d:Disease)
    WHERE d.name IN $names
    RETURN d.name AS disease, d.easy_get AS easy_get
    """
    # 查科室
    dept_cypher = """
    MATCH (d:Disease)-[:BELONGS_TO]->(dept:Department)
    WHERE d.name IN $names
    RETURN d.name AS disease, dept.name AS department
    """
    # 查检查项目
    check_cypher = """
    MATCH (d:Disease)-[:NEED_CHECK]->(c:Check)
    WHERE d.name IN $names
    RETURN d.name AS disease, collect(c.name) AS checks
    """
    # 查并发症
    comp_cypher = """
    MATCH (d:Disease)-[:ACOMPANY_WITH]->(comp:Disease)
    WHERE d.name IN $names
    RETURN d.name AS disease, collect(comp.name) AS complications
    """

    async with neo4j_driver.session() as session:
        symptoms_result = await (await session.run(symptoms_cypher, names=disease_names)).data()
        dept_result     = await (await session.run(dept_cypher,     names=disease_names)).data()
        check_result    = await (await session.run(check_cypher,    names=disease_names)).data()
        comp_result     = await (await session.run(comp_cypher,     names=disease_names)).data()
        easy_get_result = await (await session.run(easy_get_cypher, names=disease_names)).data()

    # 构建查找字典
    symptoms_map    = {r["disease"]: r["symptoms"]      for r in symptoms_result}
    dept_map        = {r["disease"]: r["department"]    for r in dept_result}
    check_map       = {r["disease"]: r["checks"]        for r in check_result}
    comp_map        = {r["disease"]: r["complications"] for r in comp_result}
    easy_get_map    = {r["disease"]: r["easy_get"] or "" for r in easy_get_result}

    for c in candidates:
        c.all_symptoms  = symptoms_map.get(c.name, [])
        c.department    = dept_map.get(c.name, "")
        c.checks        = check_map.get(c.name, [])
        c.complications = comp_map.get(c.name, [])
        c.easy_get = easy_get_map.get(c.name, "")

    return candidates
