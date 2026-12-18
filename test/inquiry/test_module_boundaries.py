"""问诊适配器必须自包含，不能再依赖已退役的平层查询模块。"""

import ast
from pathlib import Path

import pytest


@pytest.mark.parametrize("name", ["neo4j_graph", "consultation_repo"])
def test_adapter_only_imports_public_inquiry_contracts(name):
    source = Path("src/agents/inquiry/adapters") / f"{name}.py"
    allowed = {"src.agents.inquiry.state", "src.agents.inquiry.ports", "src.agents.inquiry.rules"}
    for node in ast.walk(ast.parse(source.read_text(encoding="utf-8"))):
        if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("src.agents.inquiry."):
            assert node.module in allowed, f"适配器越过契约边界：{node.module}"
