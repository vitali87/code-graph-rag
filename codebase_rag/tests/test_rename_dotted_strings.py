"""A rename rewrites the strings that spell the symbol's dotted path.

`mock.patch("pkg.core.helper")` and a `[project.scripts]` entry point
`"pkg.core:main"` name a definition by its import path. The rename rewrote
every code site and left those strings, so the test patching `helper` raised
`AttributeError` and the console script pointed at a name that no longer
existed, while the report said `applied` and `verdict.ok` (issue #2810).
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.editing.rename import _BARE_VALUE_AFTER, rename
from codebase_rag.tests.test_rename_op import _index, _write

_CORE = (
    "def helper(x):\n    return x + 1\n\n\n"
    "def main():\n    return helper(1)\n\n\n"
    "class Store:\n    def get(self):\n        return 1\n"
)
_TEST = (
    "from unittest import mock\n\n"
    "from pkg.core import main\n\n\n"
    "def test_main_uses_helper():\n"
    '    with mock.patch("pkg.core.helper", return_value=41):\n'
    "        assert main() == 41\n"
)
_PYPROJECT = (
    '[project]\nname = "renstr"\nversion = "0.1.0"\n\n'
    '[project.scripts]\nrenstr = "pkg.core:main"\n'
)


def _repo(root: Path, files: dict[str, str]) -> Path:
    for rel, text in files.items():
        _write(root, rel, text)
    return root


def _rename(root: Path, mock: MagicMock, qn_tail: str, new_name: str) -> None:
    graph = _index(root, mock)
    report = rename(
        root,
        graph.fetch_all,
        graph.project,
        f"{graph.project}.{qn_tail}",
        new_name,
        allow_heuristic=True,
    )
    assert report.applied, report.message


def _run_test(root: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            "-c",
            "from tests.test_core import test_main_uses_helper as t; t()",
        ],
        cwd=root,
        capture_output=True,
        text=True,
        encoding=cs.ENCODING_UTF8,
        check=False,
    )


@pytest.fixture
def repo(temp_repo: Path) -> Path:
    return _repo(
        temp_repo,
        {
            "pkg/__init__.py": "",
            "pkg/core.py": _CORE,
            "tests/__init__.py": "",
            "tests/test_core.py": _TEST,
            "pyproject.toml": _PYPROJECT,
        },
    )


def test_patched_dotted_path_and_entry_points_follow_rename(
    repo: Path, mock_ingestor: MagicMock
) -> None:
    _repo(
        repo,
        {
            "setup.cfg": "[options.entry_points]\nconsole_scripts =\n    renstr = pkg.core:main\n",
            "tests/test_store.py": "PATCH = 'pkg.core.Store.get'\n",
        },
    )
    _rename(repo, mock_ingestor, "pkg.core.helper", "add_one")
    test = (repo / "tests" / "test_core.py").read_text()
    assert 'mock.patch("pkg.core.add_one", return_value=41)' in test, test
    result = _run_test(repo)
    assert result.returncode == 0, result.stderr

    _rename(repo, mock_ingestor, "pkg.core.main", "run_main")
    assert 'renstr = "pkg.core:run_main"' in (repo / "pyproject.toml").read_text()
    assert "renstr = pkg.core:run_main" in (repo / "setup.cfg").read_text()

    _rename(repo, mock_ingestor, "pkg.core.Store.get", "fetch")
    assert (
        "PATCH = 'pkg.core.Store.fetch'"
        in (repo / "tests" / "test_store.py").read_text()
    )


def test_src_layout_and_multi_app_scoping(
    temp_repo: Path, mock_ingestor: MagicMock
) -> None:
    test_file = 'TARGET = "pkg.core.helper"\n'
    pyproject = '[project.scripts]\nrun = "pkg.core:helper"\n'
    root = _repo(
        temp_repo,
        {
            "apps/a/pkg/__init__.py": "",
            "apps/a/pkg/core.py": _CORE,
            "apps/a/tests/test_core.py": test_file,
            "apps/a/pyproject.toml": pyproject,
            "apps/b/pkg/__init__.py": "",
            "apps/b/pkg/core.py": _CORE,
            "apps/b/tests/test_core.py": test_file,
            "apps/b/pyproject.toml": pyproject,
        },
    )
    _rename(root, mock_ingestor, "apps.a.pkg.core.helper", "add_one")
    a, b = root / "apps" / "a", root / "apps" / "b"
    assert 'TARGET = "pkg.core.add_one"' in (a / "tests" / "test_core.py").read_text()
    assert '"pkg.core:add_one"' in (a / "pyproject.toml").read_text()
    assert (b / "tests" / "test_core.py").read_text() == test_file
    assert (b / "pyproject.toml").read_text() == pyproject


def test_unrelated_concatenated_and_ignored_strings_are_left_alone(
    repo: Path, mock_ingestor: MagicMock
) -> None:
    untouched = (
        'A = "pkg.core.helper_v2"\n'
        'B = "other.core.helper"\n'
        'C = "helper"\n'
        'D = "see pkg.core.helper for details"\n'
        'E = "xpkg.core.helper"\n'
        "MSG = \"Do not call 'pkg.core.helper' directly\"\n"
        '# mock.patch("pkg.core.helper")\n'
        'F = "pkg.core.helper" "_v2"\n'
        'G = "pkg" ".core.helper"\n'
    )
    saved = 'target = "pkg.core:main"\n'
    _repo(
        repo,
        {
            "tests/strings.py": untouched,
            ".cgrignore": "fixtures/\n",
            ".gitignore": "local.toml\n",
            "fixtures/config.toml": saved,
            "local.toml": saved,
        },
    )
    _rename(repo, mock_ingestor, "pkg.core.helper", "add_one")
    assert (repo / "tests" / "strings.py").read_text() == untouched
    _rename(repo, mock_ingestor, "pkg.core.main", "run_main")
    assert (repo / "fixtures" / "config.toml").read_text() == saved
    assert (repo / "local.toml").read_text() == saved


def test_non_utf8_encoding_and_symlinked_files_patch_cleanly(
    repo: Path, mock_ingestor: MagicMock
) -> None:
    (repo / "setup.cfg").write_bytes(
        b"[metadata]\nauthor = Ren\xe9\n\n[options.entry_points]\n"
        b"console_scripts =\n    renstr = pkg.core:main\n"
    )
    latin = (
        b'# -*- coding: latin-1 -*-\nlabel = "caf\xe9"; target = "pkg.core.helper"\n'
    )
    (repo / "tests" / "latin.py").write_bytes(latin)
    _repo(repo, {"tests/target.py": 'TARGET = "pkg.core.helper"\n'})
    try:
        (repo / "tests" / "alias.py").symlink_to("target.py")
    except OSError:
        pass

    _rename(repo, mock_ingestor, "pkg.core.main", "run_main")
    assert b"renstr = pkg.core:run_main" in (repo / "setup.cfg").read_bytes()

    _rename(repo, mock_ingestor, "pkg.core.helper", "add_one")
    assert (repo / "tests" / "latin.py").read_bytes() == latin.replace(
        b"pkg.core.helper", b"pkg.core.add_one"
    )
    assert (repo / "tests" / "target.py").read_text() == 'TARGET = "pkg.core.add_one"\n'


def test_bare_value_after_regex_and_non_backtracking() -> None:
    for after, whole in (
        ("", True),
        ("  ", True),
        (" [cli]", True),
        (" [cli, extra] ", True),
        ("[cli]# console", True),
        (" [cli] ; console", True),
        ("  # console", True),
        ("\t; console", True),
        ("\u00a0# console", True),
        (" for details", False),
        (" x", False),
        (" [cli", False),
        (" [cli] x", False),
        (" [a] [b]", False),
        (":main", False),
    ):
        assert bool(_BARE_VALUE_AFTER.match(after)) is whole, repr(after)

    long_n = 50_000
    for after in (
        " " * long_n + "x",
        " [cli]" + " " * long_n + "x",
        "[" + "a" * long_n,
    ):
        assert _BARE_VALUE_AFTER.match(after) is None
