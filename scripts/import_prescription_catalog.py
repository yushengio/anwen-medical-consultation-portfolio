"""校验来源记录并导入处方规则；不会覆盖已有规则文件。"""
import argparse
import asyncio
import hashlib
import json
from pathlib import Path
from urllib.parse import urlparse

from src.agents.knowledge.prescription_review import TrustedCatalog


def validate_catalog(data: bytes) -> TrustedCatalog:
    catalog = TrustedCatalog.model_validate_json(data)
    if catalog.version == "legacy" or not catalog.usage:
        raise ValueError("规则缺少版本和使用边界")
    keys = set()
    for drug in catalog.drugs:
        required = {"publisher", "label_updated", "retrieved_at", "specification", "verification", "maintenance", "sections"}
        if not required.issubset(drug.provenance) or urlparse(drug.source).scheme != "https":
            raise ValueError("缺少可追溯来源或版本元数据")
        for name in [drug.name, *(drug.aliases or [])]:
            if name.casefold() in keys:
                raise ValueError("药名或别名冲突，必须先审核")
            keys.add(name.casefold())
    return catalog


async def run(source: Path, output: Path):
    data = await asyncio.to_thread(source.read_bytes)
    catalog = validate_catalog(data)
    payload = catalog.model_dump_json(indent=2)
    def write():
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x", encoding="utf-8") as file:
            file.write(payload)
    await asyncio.to_thread(write)
    return {"version": catalog.version, "drugs": len(catalog.drugs), "interactions": len(catalog.interactions),
            "source_sha256": hashlib.sha256(data).hexdigest(), "expert_reviewed": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(asyncio.run(run(args.source, args.output)), ensure_ascii=False))


if __name__ == "__main__":
    main()
