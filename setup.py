from pathlib import Path

from setuptools import find_packages, setup

HERE = Path(__file__).resolve().parent


def _read_requirements() -> list[str]:
    """读取 requirements.txt，去掉注释、空行和索引行。"""
    lines = (HERE / "requirements.txt").read_text(encoding="utf-8").splitlines()
    return [
        line.strip()
        for line in lines
        if line.strip() and not line.startswith(("#", "-"))
    ]


setup(
    name="tiangong-agent",
    version="0.1.0",
    description="天宫医疗-智能体：面向医疗领域的多智能体构建框架",
    long_description=(HERE / "README.md").read_text(encoding="utf-8"),
    long_description_content_type="text/markdown",
    license="Apache License 2.0",
    python_requires=">=3.11",
    packages=find_packages(include=["src", "src.*"]),
    include_package_data=True,
    install_requires=_read_requirements(),
    extras_require={
        "dev": ["pytest", "pytest-asyncio", "httpx", "ruff", "fakeredis"],
    },
    zip_safe=False,
)
