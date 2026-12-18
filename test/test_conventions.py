import re
from pathlib import Path

PROJECT_IMPORT = re.compile(r"^\s*(?:from|import)\s+(?:agents|core|infra|modules|api|utils)\.", re.MULTILINE)


def test_project_modules_use_src_absolute_imports():
    source_root = Path(__file__).resolve().parents[1] / "src"
    violations = [
        f"{path}: {match.group(0).strip()}"
        for path in source_root.rglob("*.py")
        if (match := PROJECT_IMPORT.search(path.read_text(encoding="utf-8")))
    ]

    assert not violations, "发现未使用 src. 前缀的项目导入：\n" + "\n".join(violations)
