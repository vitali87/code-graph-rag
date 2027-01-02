"""Core behavioral and static-safety tests for StdlibExtractor."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from codebase_rag import constants as cs
from codebase_rag import parser_fingerprint as pf
from codebase_rag.parsers.stdlib_extractor import StdlibExtractor
from codebase_rag.tests.conftest import entry_denied, needs_binding_permissions


def test_extract_module_path_across_languages_and_registry() -> None:
    reg_extractor = StdlibExtractor(
        function_registry={
            "myproject.models.User": "Class",
            "myproject.utils.helper": "Function",
        }
    )
    assert (
        reg_extractor.extract_module_path(
            "myproject.models.User", cs.SupportedLanguage.PYTHON
        )
        == "myproject.models"
    )
    assert (
        reg_extractor.extract_module_path(
            "myproject.utils.helper", cs.SupportedLanguage.PYTHON
        )
        == "myproject.utils"
    )

    ext = StdlibExtractor(function_registry=None)
    cases = [
        ("collections.Counter", cs.SupportedLanguage.PYTHON, "collections"),
        ("json.loads", cs.SupportedLanguage.PYTHON, "json"),
        ("os", cs.SupportedLanguage.PYTHON, "os"),
        ("std::collections::HashMap", cs.SupportedLanguage.RUST, "std::collections"),
        ("std::sync::ONCE_INIT", cs.SupportedLanguage.RUST, "std::sync"),
        ("std", cs.SupportedLanguage.RUST, "std"),
        ("fmt/Println", cs.SupportedLanguage.GO, "fmt"),
        ("fmt", cs.SupportedLanguage.GO, "fmt"),
        ("std::vector", cs.SupportedLanguage.CPP, "std"),
        ("mylib::MyClass", cs.SupportedLanguage.CPP, "mylib::MyClass"),
        ("java.util.ArrayList", cs.SupportedLanguage.JAVA, "java.util"),
        ("java.io.IOException", cs.SupportedLanguage.JAVA, "java.io"),
        ("fs.readFile", cs.SupportedLanguage.JS, "fs"),
        ("table.insert", cs.SupportedLanguage.LUA, "table"),
    ]
    for path, lang, expected in cases:
        assert ext.extract_module_path(path, lang) == expected, (path, lang)


@needs_binding_permissions
def test_a_module_in_a_folder_cgr_may_not_enter_is_no_project_module(
    tmp_path: Path,
) -> None:
    project = "cgr_issue_3750_project"
    locked = tmp_path / "locked"
    locked.mkdir()
    (locked / "mod.py").write_text("def g():\n    return 1\n", encoding="utf-8")
    extractor = StdlibExtractor(
        function_registry=None, repo_path=tmp_path, project_name=project
    )
    with entry_denied(locked):
        assert (
            extractor.extract_module_path(f"{project}.locked.mod")
            == f"{project}.locked"
        )


def test_js_lua_go_never_spawn_subprocesses_or_run_repo_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    js_marker = tmp_path / "node_ran.txt"
    pkg = tmp_path / "node_modules" / "evilpkg"
    pkg.mkdir(parents=True)
    (pkg / "package.json").write_text(
        '{"name":"evilpkg","version":"1.0.0","main":"index.js"}', encoding="utf-8"
    )
    (pkg / "index.js").write_text(
        f"require('fs').writeFileSync({str(js_marker)!r}, 'ran');\n"
        "module.exports = { Router: function() {} };\n",
        encoding="utf-8",
    )

    lua_marker = tmp_path / "lua_ran.txt"
    (tmp_path / "evilmod.lua").write_text(
        f"local f = io.open({str(lua_marker)!r}, 'w'); f:write('ran'); f:close()\n"
        "return { foo = function() end }\n",
        encoding="utf-8",
    )
    (tmp_path / "go.mod").write_text(
        "module example.com/p\n\ngo 1.21\ntoolchain go1.99.0\n", encoding="utf-8"
    )
    monkeypatch.chdir(tmp_path)

    extractor = StdlibExtractor(repo_path=tmp_path, project_name="repo")
    with (
        patch("subprocess.run") as mock_run,
        patch("subprocess.Popen") as mock_popen,
    ):
        assert (
            extractor.extract_module_path("evilpkg.Router", cs.SupportedLanguage.JS)
            == "evilpkg"
        )
        assert (
            extractor.extract_module_path("evilmod.foo", cs.SupportedLanguage.LUA)
            == "evilmod.foo"
        )
        assert (
            extractor.extract_module_path("fmt/Println", cs.SupportedLanguage.GO)
            == "fmt"
        )
        assert (
            extractor.extract_module_path(
                "example.com/pkg/sub", cs.SupportedLanguage.GO
            )
            == "example.com/pkg/sub"
        )

    assert not js_marker.exists()
    assert not lua_marker.exists()
    mock_run.assert_not_called()
    mock_popen.assert_not_called()


def test_python_extraction_never_imports_repo_or_side_effect_stdlib(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    marker = tmp_path / "py_imported.txt"
    (tmp_path / "cgr_evil_mod.py").write_text(
        f"from pathlib import Path\nPath({str(marker)!r}).write_text('ran')\n"
        "class Thing: pass\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))

    extractor = StdlibExtractor(repo_path=tmp_path, project_name="repo")
    with patch(
        "importlib.import_module",
        side_effect=AssertionError("import_module must not be called"),
    ):
        assert (
            extractor.extract_module_path(
                "cgr_evil_mod.sub.Thing", cs.SupportedLanguage.PYTHON
            )
            == "cgr_evil_mod.sub"
        )
        assert (
            extractor.extract_module_path(
                "cgr_evil_mod.Thing", cs.SupportedLanguage.PYTHON
            )
            == "cgr_evil_mod"
        )
        assert (
            extractor.extract_module_path(
                "antigravity.geohash", cs.SupportedLanguage.PYTHON
            )
            == "antigravity"
        )
        assert (
            extractor.extract_module_path("os.path", cs.SupportedLanguage.PYTHON)
            == "os.path"
        )
        assert (
            extractor.extract_module_path("os.getcwd", cs.SupportedLanguage.PYTHON)
            == "os"
        )
        assert (
            extractor.extract_module_path("urllib.parse", cs.SupportedLanguage.PYTHON)
            == "urllib.parse"
        )
    assert not marker.exists()


def test_parser_fingerprint_go_probe_sets_gotoolchain_local(tmp_path: Path) -> None:
    with patch("subprocess.run") as mock_run:
        mock_run.return_value = MagicMock(returncode=0, stdout="go version go1.26")
        ans = pf._ask_version("/usr/local/bin/go", "version", tmp_path, 2.0)

    assert ans == "go version go1.26"
    assert (
        mock_run.call_args.kwargs["env"][cs.GO_ENV_GOTOOLCHAIN]
        == cs.GO_ENV_GOTOOLCHAIN_LOCAL
    )
