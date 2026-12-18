import asyncio
import json
import sys
from pathlib import Path

import psutil

from src.core.config import get_settings


async def parse_report(filename: str, data: bytes) -> list[tuple[int,str]]:
    settings = get_settings()
    if not data or len(data) > settings.REPORT_MAX_BYTES:
        raise ValueError("报告为空或超过大小限制")
    suffix = Path(filename).suffix.lower()
    if suffix == ".txt":
        try:
            content = data.decode("utf-8-sig")
        except UnicodeDecodeError:
            raise ValueError("文本须为UTF-8编码") from None
        if len(content) > settings.REPORT_MAX_CHARS or "\x00" in content:
            raise ValueError("文本过长或含无效字符")
        return [(1,content)]
    if suffix != ".pdf":
        raise ValueError("仅支持文本和带文本层的PDF；扫描件及图片暂无已验证的OCR能力")
    if not data.startswith(b"%PDF-"):
        raise ValueError("PDF格式损坏")
    process = await asyncio.create_subprocess_exec(
        sys.executable,"-m","src.agents.reports.pdf_parser",str(settings.REPORT_MAX_BYTES),
        str(settings.REPORT_MAX_PAGES),str(settings.REPORT_MAX_CHARS),
        stdin=asyncio.subprocess.PIPE,stdout=asyncio.subprocess.PIPE,stderr=asyncio.subprocess.DEVNULL)
    communicate = asyncio.create_task(process.communicate(data))
    try:
        async with asyncio.timeout(settings.REPORT_PARSE_TIMEOUT_SECONDS):
            while not communicate.done():
                try:
                    rss = await asyncio.to_thread(lambda:psutil.Process(process.pid).memory_info().rss)
                    if rss > settings.REPORT_PARSER_MEMORY_MB*1024*1024:
                        raise ValueError("报告解析内存超限")
                except psutil.NoSuchProcess:
                    pass
                await asyncio.sleep(0.05)
            stdout,_ = await communicate
        if process.returncode != 0:
            raise ValueError("PDF损坏、加密或超过解析限制")
        pages = [(int(number),content) for number,content in json.loads(stdout)]
        if not any(content.strip() for _,content in pages):
            raise ValueError("未检测到文本层；扫描件及图片暂无已验证的OCR能力")
        return pages
    finally:
        if process.returncode is None:
            process.kill()
        await process.wait()
        if not communicate.done():
            communicate.cancel()
        await asyncio.gather(communicate,return_exceptions=True)
