"""Select one student task while freezing the other groups' dependencies."""
from pathlib import Path
import re
import pytest
from course_support.task_isolation import FrozenDependencies


def pytest_addoption(parser):
    parser.addoption("--group", default=None, help="Test one task, for example G05.")
    parser.addoption("--strict-tasks", action="store_true", help="Compatibility flag; tests are always strict.")


def pytest_configure(config):
    root = Path(__file__).resolve().parents[1]
    explicit = config.getoption("--group")
    matches = set()
    only_group_files = True
    for arg in config.args:
        name = str(arg).split("::", 1)[0].replace("\\", "/").rsplit("/", 1)[-1]
        match = re.fullmatch(r"test_g(\d{2})\.py", name)
        if match:
            matches.add(f"G{match[1]}")
        else:
            only_group_files = False
    selected = explicit.upper() if explicit else next(iter(matches)) if only_group_files and len(matches) == 1 else None
    if selected is None:
        return
    if not re.fullmatch(r"G(?:0[1-9]|1\d|2[0-2])", selected):
        raise pytest.UsageError("--group must be G01 through G22")
    if explicit:
        number = selected[1:]
        config.args[:] = [
            str(root / "tests" / "groups" / f"test_g{number}.py"),
        ]
    guard = FrozenDependencies(root, selected)
    guard.install()
    config._minidl_group_guard = guard


def pytest_report_header(config):
    guard = getattr(config, "_minidl_group_guard", None)
    if guard:
        return f"MiniDL task {guard.group}: student source only; other groups use frozen dependencies"


def pytest_unconfigure(config):
    guard = getattr(config, "_minidl_group_guard", None)
    if guard:
        guard.close()
