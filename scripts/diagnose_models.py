"""用合成文本诊断配置中的模型连接，不输出凭证或原始错误。"""
import argparse
import asyncio
import json
import os
from datetime import datetime, timezone
from pathlib import Path

from src.core.config import get_settings
from src.core.llm import get_chat_model, get_embeddings


async def diagnose() -> dict:
    settings = get_settings()
    results = []
    for tier in ("fast", "strong"):
        try:
            model = get_chat_model(tier)
            reply = await model.ainvoke("仅回复连接正常")
            results.append({"component": "chat", "tier": tier, "model": model.model_name, "success": bool(reply.content)})
        except Exception as error:
            body = getattr(error, "body", {}) or {}
            code = body.get("code") or body.get("error", {}).get("code") if isinstance(body, dict) else None
            results.append({"component": "chat", "tier": tier, "success": False,
                            "error": type(error).__name__, "http_status": getattr(error, "status_code", None), "service_code": code})
    try:
        vectors = await get_embeddings().aembed_documents(["合成工程测试"] * 21)
        success = len(vectors) == 21 and all(len(vector) == settings.embedding_dimensions for vector in vectors)
        results.append({"component": "embedding", "model": settings.embedding_model_id,
                        "success": success, "vectors": len(vectors), "expected_dimensions": settings.embedding_dimensions})
    except Exception as error:
        results.append({"component": "embedding", "success": False, "error": type(error).__name__})
    return {"provider": settings.LLM_PROVIDER, "generated_at": datetime.now(timezone.utc).isoformat(), "probes": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embedding-provider", choices=["dashscope", "local"])
    parser.add_argument("--provider", choices=["dashscope", "deepseek"])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("请使用新的输出路径")
    if args.provider:
        os.environ["LLM_PROVIDER"] = args.provider
        get_settings.cache_clear()
    if args.embedding_provider:
        os.environ["EMBEDDING_PROVIDER"] = args.embedding_provider
        get_settings.cache_clear()
    result = asyncio.run(diagnose())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    for probe in result["probes"]:
        print(probe["component"], probe.get("tier", ""), "成功" if probe["success"] else "失败")
    if not all(probe["success"] for probe in result["probes"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
