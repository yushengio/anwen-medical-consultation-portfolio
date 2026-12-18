"""下载并校验医学 JSONL 数据文件。"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from urllib.request import urlopen

DATA_URL = "https://raw.githubusercontent.com/liuhuanyong/QASystemOnMedicalKG/master/data/medical.json"
TARGET = Path(__file__).resolve().parents[1] / "data" / "raw" / "medical.json"
MIN_RECORDS = 8000


def count_jsonl_records(path: Path) -> int:
    """统计可解析的 JSONL 记录；任一非空行非法即视为校验失败。"""
    count = 0
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"第 {line_number} 行不是有效 JSON") from exc
            count += 1
    return count


def main() -> int:
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    if TARGET.exists():
        try:
            count = count_jsonl_records(TARGET)
        except (OSError, UnicodeDecodeError, ValueError):
            count = 0
        if count >= MIN_RECORDS:
            print(f"数据文件已存在且有效（{count} 条），已存在，跳过下载。")
            return 0

    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=TARGET.parent, prefix="medical.", suffix=".tmp", delete=False
        ) as temp_file:
            temp_path = Path(temp_file.name)
            with urlopen(DATA_URL, timeout=60) as response:
                while chunk := response.read(1024 * 1024):
                    temp_file.write(chunk)

        count = count_jsonl_records(temp_path)
        if count < MIN_RECORDS:
            raise ValueError(f"记录数不足：需要至少 {MIN_RECORDS} 条，实际 {count} 条")
        os.replace(temp_path, TARGET)
        print(f"数据下载并校验完成：{TARGET}（{count} 条）")
        return 0
    except Exception as exc:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
        print(f"下载或校验失败：{exc}")
        print(f"请手动从 {DATA_URL} 下载，并保存到 {TARGET}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
