from pathlib import Path

from packaging.requirements import Requirement


def test_windows_only_packages_are_marked_for_windows():
    requirements_file = Path(__file__).resolve().parents[1] / "requirements.txt"
    lines = [line.strip() for line in requirements_file.read_text(encoding="utf-8").splitlines()]
    windows_packages = {"pywin32", "pywin32-ctypes"}
    entries = {
        Requirement(line).name.lower(): Requirement(line)
        for line in lines
        if line and not line.startswith("#") and Requirement(line).name.lower() in windows_packages
    }

    assert entries.keys() == windows_packages
    for requirement in entries.values():
        assert requirement.marker is not None
        assert requirement.marker.evaluate({"sys_platform": "win32"})
        assert not requirement.marker.evaluate({"sys_platform": "linux"})
