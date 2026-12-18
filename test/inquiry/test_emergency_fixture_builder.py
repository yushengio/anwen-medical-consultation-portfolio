import json
import subprocess
import sys
from pathlib import Path


async def test_builder_selects_unique_symptom_fields_and_keeps_candidates_for_review(tmp_path):
    from scripts.build_emergency_symptom_fixture import build_fixture

    source, output = tmp_path / "medical.json", tmp_path / "fixtures" / "symptoms.json"
    source.write_text(
        json.dumps({"name": "不能混入的胸痛疾病", "symptom": ["偏瘫", "四肢无力", "反复高热", "无关症状"]}, ensure_ascii=False)
        + "\n" + json.dumps({"symptom": ["偏瘫", "上腹部疼痛", "惊厥"]}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    result = await build_fixture(source, output)

    assert json.loads(output.read_text(encoding="utf-8")) == result
    assert result["unique_symptom_count"] == 6
    assert result["symptoms"]["一侧肢体无力"] == ["偏瘫", "四肢无力"]
    assert result["symptoms"]["高热"] == ["反复高热"]
    assert result["symptoms"]["腹痛"] == ["上腹部疼痛"]
    assert result["symptoms"]["抽搐"] == ["惊厥"]
    assert result["symptoms"]["胸痛"] == []
    assert "无关症状" not in str(result)


def test_builder_cli_generates_deterministic_small_fixture(tmp_path):
    source, output = tmp_path / "medical.json", tmp_path / "result.json"
    source.write_text('{"symptom":["偏瘫","胸痛","呕血"]}\n', encoding="utf-8")
    command = [sys.executable, "-m", "scripts.build_emergency_symptom_fixture", "--source", str(source), "--output", str(output)]
    repo = Path(__file__).resolve().parents[2]

    first = subprocess.run(command, cwd=repo, capture_output=True, check=False)

    assert first.returncode == 0, first.stderr
    original = output.read_bytes()
    second = subprocess.run(command, cwd=repo, capture_output=True, check=False)
    assert second.returncode == 0, second.stderr
    assert output.read_bytes() == original
    assert len(original) < 2048


async def test_keyword_fixture_keeps_hits_from_both_keyword_and_graph_mapping(tmp_path):
    from scripts.build_emergency_symptom_fixture import build_fixture

    source, output = tmp_path / "medical.json", tmp_path / "keywords.json"
    source.write_text(
        json.dumps({"symptom": ["惊厥", "口角肌肉的抽搐", "无关症状"]}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    result = await build_fixture(source, output, mode="keywords")

    assert result["keywords"]["抽搐"] == {"抽搐": ["口角肌肉的抽搐"], "惊厥": ["惊厥"]}
    assert result["keywords"]["轻生"] == {"轻生": [], "自杀行为": []}
    assert json.loads(output.read_text(encoding="utf-8")) == result
    assert "无关症状" not in str(result)


def test_keyword_fixture_cli_writes_mapped_hits(tmp_path):
    source, output = tmp_path / "medical.json", tmp_path / "keywords.json"
    source.write_text('{"symptom":["惊厥","呕血"]}\n', encoding="utf-8")
    result = subprocess.run(
        [sys.executable, "-m", "scripts.build_emergency_symptom_fixture", "--mode", "keywords",
         "--source", str(source), "--output", str(output)],
        cwd=Path(__file__).resolve().parents[2], capture_output=True, check=False,
    )

    assert result.returncode == 0, result.stderr
    fixture = json.loads(output.read_text(encoding="utf-8"))
    assert fixture["keywords"]["抽搐"]["惊厥"] == ["惊厥"]
    assert fixture["keywords"]["吐血"]["呕血"] == ["呕血"]
