"""从原始 JSONL 提取急症别名审查清单；运行 python -m scripts.build_emergency_symptom_fixture。"""
import argparse
import asyncio
import hashlib
import json
from pathlib import Path

from src.agents.inquiry.rules import _EMERGENCY_GRAPH_TERMS, EMERGENCY_COMBINATIONS, EMERGENCY_KEYWORDS

ROOT = Path(__file__).resolve().parents[1]
# 候选检索词独立于正式别名表；保留普通无力、发热、局部痉挛等对照，不能自动视为急症别名。
CANDIDATE_TERMS = {
    "胸痛": ("胸痛", "胸口痛", "胸口疼", "胸口闪电疼痛", "一咳嗽胸口就疼", "心前区隐痛"),
    "呼吸困难": ("呼吸困难", "喘不上气", "气短", "气促", "呼吸急促", "呼吸窘迫"),
    "头痛": ("头痛", "头疼"),
    "呕吐": ("呕吐", "吐了"),
    "一侧肢体无力": (
        "一侧肢体", "单侧肢体", "偏瘫", "偏身麻木", "四肢无力", "上肢无力", "下肢无力", "对称性肌无力",
    ),
    "高热": ("高热", "高烧", "发热"),
    "抽搐": ("抽搐", "惊厥", "儿童抽动症", "局部肢体抽动", "热痉挛", "腓肠肌痉挛"),
    "腹痛": ("腹痛", "肚子疼", "肚子痛", "腹部疼痛"),
    "呕血": ("呕血", "吐血"),
}


def _read_source(source: Path, mode: str) -> dict:
    """在工作线程逐行读取，不把 47MB 文件整体载入内存。"""
    names, digest = set(), hashlib.sha256()
    with source.open("rb") as stream:
        for line in stream:
            digest.update(line)
            if not line.strip():
                continue
            names.update(name for name in json.loads(line).get("symptom", []) if name)
    metadata = {
        "source": source.name,
        "source_sha256": digest.hexdigest(),
        "unique_symptom_count": len(names),
    }
    if mode == "keywords":
        return {
            **metadata,
            "keywords": {
                keyword: {
                    term: sorted(name for name in names if term in name)
                    for term in (keyword, *_EMERGENCY_GRAPH_TERMS.get(keyword, ()))
                }
                for keyword in EMERGENCY_KEYWORDS
            },
        }
    standards = dict.fromkeys(symptom for combination in EMERGENCY_COMBINATIONS for symptom in combination)
    return {
        **metadata,
        "symptoms": {
            symptom: sorted(name for name in names if any(term in name for term in CANDIDATE_TERMS[symptom]))
            for symptom in standards
        },
    }


def _write_fixture(output: Path, result: dict) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")


async def build_fixture(source: Path, output: Path, *, mode: str = "combinations") -> dict:
    if mode not in {"combinations", "keywords"}:
        raise ValueError("请选择组合或单关键词模式")
    result = await asyncio.to_thread(_read_source, source, mode)
    await asyncio.to_thread(_write_fixture, output, result)
    return result


async def main() -> None:
    parser = argparse.ArgumentParser(description="生成急症组合的图谱症状审查清单")
    parser.add_argument("--source", type=Path, default=ROOT / "data/raw/medical.json")
    parser.add_argument("--mode", choices=["combinations", "keywords"], default="combinations")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or ROOT / "test/fixtures" / (
        "emergency_graph_keywords.json" if args.mode == "keywords" else "emergency_graph_symptoms.json"
    )
    result = await build_fixture(args.source, output, mode=args.mode)
    print(f"已核对 {result['unique_symptom_count']} 个唯一症状，输出 {output}")


if __name__ == "__main__":
    asyncio.run(main())
