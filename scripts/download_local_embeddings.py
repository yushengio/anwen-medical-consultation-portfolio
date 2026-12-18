"""固定版本下载中文本地 ONNX 嵌入模型，权重保存在项目数据目录。"""
import argparse
import hashlib
import json
from pathlib import Path

from huggingface_hub import snapshot_download

from src.core.config import get_settings

REPOSITORY = "Qdrant/bge-small-zh-v1.5"
REVISION = "46fbe35fd4374a00fee7de77dfddaeb6dd6a2c59"
FILES = ["model_optimized.onnx", "config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "vocab.txt"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path", type=Path, default=Path(get_settings().LOCAL_EMBEDDING_PATH))
    args = parser.parse_args()
    args.path.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        REPOSITORY, revision=REVISION, local_dir=args.path, token=False, allow_patterns=FILES,
    )
    hashes = {name: hashlib.sha256((args.path / name).read_bytes()).hexdigest() for name in FILES}
    manifest = {
        "source_model": "BAAI/bge-small-zh-v1.5", "repo_id": REPOSITORY,
        "revision": REVISION, "dimensions": 512, "license": "MIT", "sha256": hashes,
    }
    (args.path / "download-manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print("本地模型下载完成，已记录版本和文件哈希。")


if __name__ == "__main__":
    main()
