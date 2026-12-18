import pytest

from src.agents.knowledge.graph_rag import search_graph, search_graph_raw, validate_cypher


def test_cypher_is_parameterized_and_gets_default_limit():
    query = validate_cypher(
        "MATCH (d:Disease)-[:HAS_SYMPTOM]->(s:Symptom) WHERE s.name = $symptom RETURN d.name AS disease",
        {"symptom": "头痛"},
    )

    assert query.cypher.endswith("LIMIT 50")
    assert query.params == {"symptom": "头痛"}
    assert validate_cypher("MATCH (d:Disease) RETURN d.name", {}).cypher.endswith("LIMIT 50")


@pytest.mark.parametrize("cypher", [
    "CREATE (:Disease)",
    "MATCH (d:Disease) DELETE d RETURN d",
    "MATCH (d:Disease) SET d.name = $name RETURN d",
    "CALL db.labels()",
    "LOAD CSV FROM $url AS row RETURN row",
    "RETURN apoc.cypher.run($query, {})",
])
def test_cypher_rejects_writes_and_unsupported_clauses(cypher):
    with pytest.raises(ValueError):
        validate_cypher(cypher, {"name": "x", "url": "x", "query": "x"})


@pytest.mark.parametrize("cypher", [
    "MATCH (a)-[:HAS_SYMPTOM]->(b)-[:BELONGS_TO]->(c)-[:NEED_CHECK]->(d)-[:DO_EAT]->(e) RETURN e",
    "MATCH (d:Disease)-[:ACOMPANY_WITH*1..4]->(other:Disease) RETURN other",
    "MATCH (d:Disease)-[:ACOMPANY_WITH*]->(other:Disease) RETURN other",
])
def test_cypher_rejects_more_than_three_or_unbounded_hops(cypher):
    with pytest.raises(ValueError):
        validate_cypher(cypher, {})


def test_cypher_rejects_inline_values_and_limits_over_fifty():
    with pytest.raises(ValueError):
        validate_cypher("MATCH (d:Disease) WHERE d.name = '病名' RETURN d LIMIT 50", {})
    with pytest.raises(ValueError):
        validate_cypher("MATCH (d:Disease) RETURN d LIMIT 1000", {})


@pytest.mark.asyncio
async def test_search_graph_uses_structured_plan_and_read_transaction(fake_llm):
    class Transaction:
        async def run(self, query, **parameters):
            assert query.text.endswith("LIMIT 50")
            assert parameters == {"symptom": "头痛"}

            class Result:
                async def data(self):
                    return [{"name": "演示疾病"}]

            return Result()

    class Session:
        def __init__(self):
            self.read_transaction = False

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            return False

        async def execute_read(self, work):
            self.read_transaction = True
            return await work(Transaction())

    class Driver:
        def __init__(self):
            self.session_instance = Session()

        def session(self, *, default_access_mode):
            assert default_access_mode == "READ"
            return self.session_instance

    driver = Driver()
    llm = fake_llm([{"cypher": "MATCH (d:Disease)-[:HAS_SYMPTOM]->(s:Symptom) WHERE s.name = $symptom RETURN d.name AS name", "params": {"symptom": "头痛"}}])

    assert await search_graph_raw("头痛", driver, llm) == [{"name": "演示疾病"}]
    assert driver.session_instance.read_transaction
    llm.assert_exhausted()


@pytest.mark.asyncio
async def test_invalid_cypher_error_does_not_leak_query_or_value(fake_llm):
    cypher = "CREATE (:Disease {name: $secret})"

    class Driver:
        def session(self, **_kwargs):
            pytest.fail("无效查询不能进入数据库")

    reply = await search_graph("测试", Driver(), fake_llm([{"cypher": cypher, "params": {"secret": "敏感值"}}]))

    assert "核验失败" in reply
    assert cypher not in reply and "敏感值" not in reply
