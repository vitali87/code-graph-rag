"""The compilers and formatters cgr runs come from an absolute `PATH` entry,
never from the folder it was started in, which is often the checkout."""

import ast
import os
from collections.abc import Callable
from pathlib import Path
from unittest.mock import MagicMock

import pytest

import codebase_rag
from codebase_rag import constants as cs
from codebase_rag import parser_fingerprint
from codebase_rag.config import settings
from codebase_rag.editing.patcher import formatter_check
from codebase_rag.parsers import build_lock
from codebase_rag.parsers.csharp_frontend import frontend as csharp
from codebase_rag.parsers.dart_frontend import frontend as dart
from codebase_rag.parsers.go_frontend import frontend as go
from codebase_rag.parsers.java_frontend import frontend as java
from codebase_rag.parsers.lua_frontend import frontend as lua
from codebase_rag.parsers.ts_frontend import frontend as ts

_PROGRAMS = (
    "dart",
    "dotnet",
    "go",
    "gofmt",
    "java",
    "javac",
    "lua-language-server",
    "node",
    "npm",
    "php",
)
# `program_on_path` itself, Docker for the stack the user starts, and the
# symbolizers of a trace the user asks for.
_OWN_LOOKUP = {"utils/path_utils.py", "stack/manager.py", "trace/instrumented.py"}


@pytest.fixture
def planted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """Every program in the current directory, which `PATH` names only by
    relative entries."""
    for name in _PROGRAMS:
        for spelling in (name, f"{name}.bat"):
            (tmp_path / spelling).write_text("")
            (tmp_path / spelling).chmod(0o755)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PATH", os.pathsep.join(("", ".")))
    monkeypatch.setattr(settings, "CGR_HOME", tmp_path / "home")
    run = MagicMock()
    monkeypatch.setattr(build_lock.subprocess, "run", run)
    return run


@pytest.mark.parametrize(
    "found",
    [
        csharp.csharp_frontend_available,
        dart.dart_frontend_available,
        go.go_frontend_available,
        java.java_frontend_available,
        lua.lua_frontend_available,
        ts.ts_frontend_available,
        ts._install,
        lambda: build_lock.toolchain_runs("php", 1),
        lambda: formatter_check(cs.SupportedLanguage.GO, b"package a\n", ".go")[1],
    ],
    ids=["dotnet", "dart", "go", "java", "lua", "node", "npm", "php", "gofmt"],
)
def test_a_program_in_the_current_directory_is_not_found(
    planted: MagicMock, found: Callable[[], bool | None]
) -> None:
    assert not found()
    planted.assert_not_called()


def test_the_fingerprint_asks_no_program_of_the_current_directory(
    planted: MagicMock,
) -> None:
    probe = parser_fingerprint._probe_version("go", "version", None, None)
    assert probe == parser_fingerprint._TOOL_ABSENT
    planted.assert_not_called()


def test_every_other_lookup_goes_through_program_on_path() -> None:
    package = Path(codebase_rag.__file__).parent
    lookups = {
        path.relative_to(package).as_posix()
        for path in package.rglob("*.py")
        if "tests" not in path.relative_to(package).parts
        and "shutil.which" in (source := path.read_text(encoding="utf-8"))
        and any(
            ast.unparse(node.func) == "shutil.which"
            for node in ast.walk(ast.parse(source))
            if isinstance(node, ast.Call)
        )
    }
    assert lookups == _OWN_LOOKUP
