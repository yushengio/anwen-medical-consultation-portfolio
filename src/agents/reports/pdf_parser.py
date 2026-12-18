"""受父进程时间/内存监控的PDF解析子进程，不访问网络或执行文档脚本。"""
import io
import json
import sys

from pypdf import PdfReader


def main():
    limit, max_pages, max_chars = map(int,sys.argv[1:4])
    data = sys.stdin.buffer.read(limit+1)
    if len(data) > limit:
        raise ValueError("文件过大")
    reader = PdfReader(io.BytesIO(data),strict=True)
    if reader.is_encrypted or len(reader.pages) > max_pages:
        raise ValueError("加密或页数超限")
    pages, count = [], 0
    for index,page in enumerate(reader.pages,1):
        content = page.extract_text() or ""
        count += len(content)
        if count > max_chars:
            raise ValueError("文本过长")
        pages.append((index,content))
    sys.stdout.write(json.dumps(pages,ensure_ascii=True))


if __name__ == "__main__":
    main()
