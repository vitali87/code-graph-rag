"""libclang from pip has no `stdarg.h` or `stddef.h` of its own. An installed
clang supplies them, or every file that reaches one stops at that include."""

import json
import os
import subprocess
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag import graph_updater as gu
from codebase_rag.parsers.cpp_frontend import cpp_frontend_available, headers
from codebase_rag.parsers.cpp_frontend import frontend as cpp
from codebase_rag.tests.conftest import run_updater
from codebase_rag.utils.path_utils import program_on_path

pytestmark = pytest.mark.skipif(
    not cpp_frontend_available(), reason="requires libclang"
)

_HEADER = """\
#include <stdarg.h>
#include <stddef.h>
int pick(size_t v);
int pick(double v);
"""


@pytest.fixture(autouse=True)
def _fresh_lookup() -> None:
    headers._library_has_headers.cache_clear()
    headers._ask.cache_clear()


def _calls(root: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, str]:
    monkeypatch.setattr(gu.settings, "CPP_FRONTEND", cs.CppFrontend.HYBRID)
    sink = MagicMock()
    run_updater(root, sink)
    return {
        edge.args[2][2]: edge.kwargs["properties"][cs.KEY_RESOLUTION]
        for edge in sink.ensure_relationship_batch.call_args_list
        if edge.args[1] == "CALLS" and edge.args[0][2] == "demo.use.use"
    }


def _project(root: Path) -> Path:
    root.mkdir()
    (root / "pick.h").write_text(_HEADER)
    (root / "pick.cpp").write_text(
        '#include "pick.h"\nint pick(size_t v) { return 1; }\n'
        "int pick(double v) { return 2; }\n"
    )
    (root / "use.cpp").write_text(
        '#include "pick.h"\nint use(size_t v) { return pick(v); }\n'
    )
    (root / "compile_commands.json").write_text(
        json.dumps(
            [
                {
                    "directory": str(root),
                    "arguments": ["clang++", "-std=c++17", "-c", file],
                    "file": file,
                }
                for file in ("use.cpp", "pick.cpp")
            ]
        )
    )
    return root


def test_a_type_from_a_compiler_header_selects_the_overload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if headers.resource_dir() is None:
        pytest.skip("requires clang's own headers")
    assert _calls(_project(tmp_path / "demo"), monkeypatch) == {
        "demo.pick.pick": cs.EdgeResolution.EXACT
    }


def test_a_command_that_names_its_headers_keeps_them(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(headers, "resource_dir", lambda: "/usr/lib/clang/21")
    assert headers.with_compiler_headers(["-c", "a.cpp"]) == [
        "-resource-dir",
        "/usr/lib/clang/21",
        "-c",
        "a.cpp",
    ]
    for own in (
        ["-resource-dir", "/opt/clang"],
        ["-resource-dir=/opt/clang"],
        ["-nostdinc"],
        ["-nobuiltininc"],
    ):
        assert headers.with_compiler_headers(own) == own


@pytest.mark.parametrize("answer", ["", "/no/such/dir", "relative/dir"])
def test_an_unusable_answer_from_clang_adds_no_flag(
    answer: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(headers, "_library_has_headers", lambda: False)
    monkeypatch.setattr(headers, "program_on_path", lambda name: __file__)
    run = MagicMock(return_value=subprocess.CompletedProcess(["clang"], 0, answer))
    monkeypatch.setattr(headers.subprocess, "run", run)
    assert headers.resource_dir() is None
    run.assert_called_once()
    assert headers.with_compiler_headers(["-c", "a.cpp"]) == ["-c", "a.cpp"]


def test_no_clang_or_a_library_with_its_own_headers_starts_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run = MagicMock()
    monkeypatch.setattr(headers.subprocess, "run", run)
    monkeypatch.setattr(headers, "_library_has_headers", lambda: True)
    assert headers.resource_dir() is None
    monkeypatch.setattr(headers, "_library_has_headers", lambda: False)
    monkeypatch.setattr(headers, "program_on_path", lambda name: None)
    assert headers.resource_dir() is None
    run.assert_not_called()


def test_a_clang_installed_or_replaced_while_running_is_asked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clang, answers = tmp_path / "clang", ["old", "new"]
    for name in answers:
        (tmp_path / name / "include").mkdir(parents=True)
        (tmp_path / name / "include" / "stdarg.h").write_text("")
    run = MagicMock(
        side_effect=[
            subprocess.CompletedProcess([], 0, str(tmp_path / name)) for name in answers
        ]
    )
    monkeypatch.setattr(headers.subprocess, "run", run)
    monkeypatch.setattr(headers, "_library_has_headers", lambda: False)
    monkeypatch.setattr(headers, "program_on_path", lambda name: None)
    assert headers.resource_dir() is None

    monkeypatch.setattr(headers, "program_on_path", lambda name: str(clang))
    assert headers.resource_dir() is None
    for changed, name in enumerate(answers, 1):
        clang.write_text(name)
        os.utime(clang, (changed, changed))
        assert headers.resource_dir() == str(tmp_path / name)
        assert headers.resource_dir() == str(tmp_path / name)
    assert run.call_count == len(answers)


@pytest.mark.parametrize("before", [(), ("", ".")])
def test_the_compiler_never_comes_from_the_current_directory(
    before: tuple[str, ...], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Windows looks in the current directory before PATH, and finds a program
    # by its extension. Elsewhere an empty or `.` entry of PATH does the same.
    checkout, installed = tmp_path / "checkout", tmp_path / "bin"
    for folder in (checkout, installed):
        folder.mkdir()
        for name in ("clang", "clang.bat"):
            (folder / name).write_text("")
            (folder / name).chmod(0o755)
    monkeypatch.chdir(checkout)
    monkeypatch.setenv("PATH", os.pathsep.join((*before, str(installed))))
    found = program_on_path("clang")
    assert found is not None
    assert Path(found).parent == installed

    monkeypatch.setenv("PATH", os.pathsep.join(("", ".")))
    assert program_on_path("clang") is None


def test_declarations_outside_the_checkout_are_not_walked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    system = tmp_path / "system"
    system.mkdir()
    (system / "big.h").write_text("inline int outside() { return 1; }\n")
    root = tmp_path / "demo"
    root.mkdir()
    (root / "use.cpp").write_text(
        "#include <big.h>\nint inside() { return outside(); }\n"
    )
    (root / "compile_commands.json").write_text(
        json.dumps(
            [
                {
                    "directory": str(root),
                    "arguments": [
                        "clang++",
                        "-isystem",
                        str(system),
                        "-c",
                        "use.cpp",
                    ],
                    "file": "use.cpp",
                }
            ]
        )
    )
    files: set[str] = set()
    process = cpp._Collector.process

    def spy(self, cursor, enclosing):
        if cursor.location.file is not None:
            files.add(Path(cursor.location.file.name).name)
        return process(self, cursor, enclosing)

    monkeypatch.setattr(cpp._Collector, "process", spy)
    _calls(root, monkeypatch)
    assert files == {"use.cpp"}
