"""Core behavioral and static-safety tests for StdlibExtractor."""

from __future__ import annotations

import os
import site
import sys
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from codebase_rag import constants as cs
from codebase_rag import parser_fingerprint as pf
from codebase_rag.parsers import stdlib_extractor as se
from codebase_rag.parsers.stdlib_extractor import StdlibExtractor
from codebase_rag.tests.conftest import entry_denied, needs_binding_permissions


@pytest.fixture(autouse=True)
def reset_caches() -> None:
    se._STDLIB_CACHE.clear()
    se._CACHE_TIMESTAMPS.clear()
    se._EXTERNAL_TOOLS.clear()


def test_cache_ttl_persistence_clear_and_stats(tmp_path: Path) -> None:
    se._cache_stdlib_result("python", "json.loads", "json")
    assert se._get_cached_stdlib_result("python", "json.loads") == "json"
    assert se._get_cached_stdlib_result("python", "missing.mod") is None

    # TTL expiration evicts stale entry.
    se._cache_stdlib_result("python", "os.path", "os")
    se._CACHE_TIMESTAMPS["python:os.path"] = time.time() - (cs.IMPORT_CACHE_TTL + 100)
    assert se._get_cached_stdlib_result("python", "os.path") is None
    assert "python:os.path" not in se._STDLIB_CACHE

    # Save, reload, stats, and clear.
    with patch.object(Path, "home", return_value=tmp_path):
        se._cache_stdlib_result("javascript", "fs.readFile", "fs")
        se.flush_stdlib_cache()
        cache_file = tmp_path / ".cache" / "codebase_rag" / "stdlib_cache.json"
        assert cache_file.exists()

        se._STDLIB_CACHE.clear()
        se._CACHE_TIMESTAMPS.clear()
        se.load_persistent_cache()
        assert "javascript:fs.readFile" in se._STDLIB_CACHE

        stats = se.get_stdlib_cache_stats()
        assert stats["cache_entries"] >= 2
        assert stats["total_cached_results"] >= 2

        se.clear_stdlib_cache()
        assert len(se._STDLIB_CACHE) == 0
        assert not cache_file.exists()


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


def test_stdlib_reexports_real_deps_and_wildcard_dunder_all_without_loading(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for mod_name in ("decimal", "sqlite3", "multiprocessing", "socket", "unittest"):
        monkeypatch.delitem(sys.modules, mod_name, raising=False)

    se._static_module_info.cache_clear()
    extractor = StdlibExtractor()
    with patch(
        "importlib.import_module",
        side_effect=AssertionError("import_module must not be called"),
    ):
        for path, expected in [
            ("decimal.localcontext", "decimal"),
            ("sqlite3.connect", "sqlite3"),
            ("multiprocessing.get_context", "multiprocessing"),
            ("socket.gethostname", "socket"),
            ("hashlib.sha256", "hashlib"),
            ("unittest.main", "unittest"),
            ("collections.abc", "collections.abc"),
            ("asyncio.events", "asyncio.events"),
            ("asyncio.BaseEventLoop", "asyncio"),
            ("asyncio.create_task", "asyncio"),
            ("xml.etree", "xml.etree"),
            ("pytest.fixture", "pytest"),
            ("loguru.logger", "loguru"),
        ]:
            assert (
                extractor.extract_module_path(path, cs.SupportedLanguage.PYTHON)
                == expected
            ), path


def test_installed_third_party_and_companion_stubs_classify_statically(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    site_dir = tmp_path / "site-packages"
    acme_plugins = site_dir / "acme" / "plugins"
    acme_plugins.mkdir(parents=True)
    marker = tmp_path / "acme_ran.txt"
    (site_dir / "acme" / "__init__.py").write_text(
        f"from pathlib import Path\nPath({str(marker)!r}).write_text('ran')\n"
        "def top_fn(): pass\n",
        encoding="utf-8",
    )
    (acme_plugins / "__init__.py").write_text(
        "def plugin_helper(): pass\n", encoding="utf-8"
    )
    (acme_plugins / "codec.py").write_text("def decode(): pass\n", encoding="utf-8")

    ext_suffix = se._EXT_SUFFIXES[0]
    (site_dir / f"fastjson{ext_suffix}").write_bytes(b"not-a-real-so")
    stubs_dir = site_dir / "fastjson-stubs"
    stubs_dir.mkdir()
    (stubs_dir / "__init__.pyi").write_text(
        "def dumps(obj: object) -> str: ...\ndef loads(s: str) -> object: ...\n",
        encoding="utf-8",
    )

    repo = tmp_path / "app"
    repo.mkdir()
    se._static_module_info.cache_clear()
    monkeypatch.setattr(se, "_installed_package_roots", lambda: (site_dir,))
    extractor = StdlibExtractor(repo_path=repo, project_name="app")
    with patch(
        "importlib.import_module",
        side_effect=AssertionError("import_module must not be called"),
    ):
        assert (
            extractor.extract_module_path("acme.top_fn", cs.SupportedLanguage.PYTHON)
            == "acme"
        )
        assert (
            extractor.extract_module_path(
                "acme.plugins.codec", cs.SupportedLanguage.PYTHON
            )
            == "acme.plugins.codec"
        )
        assert (
            extractor.extract_module_path(
                "acme.plugins.plugin_helper", cs.SupportedLanguage.PYTHON
            )
            == "acme.plugins"
        )
        assert (
            extractor.extract_module_path("fastjson.dumps", cs.SupportedLanguage.PYTHON)
            == "fastjson"
        )
        assert (
            extractor.extract_module_path(
                "fastjson.submod", cs.SupportedLanguage.PYTHON
            )
            == "fastjson.submod"
        )
    assert not marker.exists()


def test_inaccessible_package_directory_treated_as_absent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    site_dir = tmp_path / "site-packages"
    locked = site_dir / "locked_pkg"
    locked.mkdir(parents=True)
    (locked / "__init__.py").write_text("def helper(): pass\n", encoding="utf-8")

    se._static_module_info.cache_clear()
    monkeypatch.setattr(se, "_installed_package_roots", lambda: (site_dir,))
    real_stat, real_isdir, real_isfile = os.stat, os.path.isdir, os.path.isfile

    def deny_stat(path: object, *args: object, **kwargs: object) -> object:
        if "locked_pkg" in str(path):
            raise PermissionError("permission denied")
        return real_stat(path, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(os, "stat", deny_stat)
    monkeypatch.setattr(
        os.path, "isdir", lambda p: False if "locked_pkg" in str(p) else real_isdir(p)
    )
    monkeypatch.setattr(
        os.path, "isfile", lambda p: False if "locked_pkg" in str(p) else real_isfile(p)
    )

    extractor = StdlibExtractor()
    assert (
        extractor.extract_module_path("locked_pkg.helper", cs.SupportedLanguage.PYTHON)
        == "locked_pkg.helper"
    )
    assert (
        extractor.extract_module_path("locked_pkg.Helper", cs.SupportedLanguage.PYTHON)
        == "locked_pkg"
    )


def test_dunder_all_subpackages_diamond_and_empty_wildcards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    site_dir = tmp_path / "site-packages"
    # Subpackage listed in __all__ + regular + dynamic exports.
    myxml = site_dir / "myxml"
    (myxml / "etree").mkdir(parents=True)
    (myxml / "etree" / "__init__.py").write_text("", encoding="utf-8")
    (myxml / "main.py").write_text("def main(): pass\n", encoding="utf-8")
    (myxml / "__init__.py").write_text(
        "from .main import main\n__all__ = ['etree', 'main', 'dynamic_fn']\n",
        encoding="utf-8",
    )

    # Namespace subpackage listed in __all__.
    ns_parent = site_dir / "ns_parent"
    (ns_parent / "plugins").mkdir(parents=True)
    (ns_parent / "__init__.py").write_text(
        "__all__ = ['plugins', 'leaf_fn']\n", encoding="utf-8"
    )
    (ns_parent / "plugins" / "codec.py").write_text(
        "def encode(): pass\n", encoding="utf-8"
    )

    # Diamond wildcard import does not block shorter path.
    diamond = site_dir / "diamond_pkg"
    diamond.mkdir(parents=True)
    (diamond / "__init__.py").write_text(
        "from .wrapper import *\nfrom .bridge import *\n", encoding="utf-8"
    )
    (diamond / "wrapper.py").write_text("from .bridge import *\n", encoding="utf-8")
    (diamond / "bridge.py").write_text("from .leaf import *\n", encoding="utf-8")
    (diamond / "leaf.py").write_text("def helper(): pass\n", encoding="utf-8")

    # Explicit empty __all__ blocks wildcard exports.
    empty_all = site_dir / "empty_all_pkg"
    empty_all.mkdir(parents=True)
    (empty_all / "__init__.py").write_text("from .impl import *\n", encoding="utf-8")
    (empty_all / "impl.py").write_text(
        "__all__ = []\ndef codec(): pass\n", encoding="utf-8"
    )
    (empty_all / "codec.py").write_text("def decode(): pass\n", encoding="utf-8")

    se._static_module_info.cache_clear()
    monkeypatch.setattr(se, "_installed_package_roots", lambda: (site_dir,))
    extractor = StdlibExtractor()
    for path, expected in [
        ("myxml.etree", "myxml.etree"),
        ("myxml.main", "myxml"),
        ("myxml.dynamic_fn", "myxml"),
        ("ns_parent.plugins", "ns_parent.plugins"),
        ("ns_parent.leaf_fn", "ns_parent"),
        ("diamond_pkg.helper", "diamond_pkg"),
        ("empty_all_pkg.codec", "empty_all_pkg.codec"),
    ]:
        assert (
            extractor.extract_module_path(path, cs.SupportedLanguage.PYTHON) == expected
        ), path


def test_installed_namespace_package_and_user_site_packages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    site_dir = tmp_path / "site-packages"
    repo_dir = tmp_path / "repo"
    repo_dir.mkdir()
    cloud_dir = site_dir / "google" / "cloud"
    cloud_dir.mkdir(parents=True)
    (cloud_dir / "storage.py").write_text(
        "class Client: pass\ndef connect(): pass\n", encoding="utf-8"
    )

    se._static_module_info.cache_clear()
    monkeypatch.setattr(se, "_installed_package_roots", lambda: (site_dir,))
    extractor = StdlibExtractor(repo_path=repo_dir, project_name="demo")
    assert (
        extractor.extract_module_path(
            "google.cloud.storage", cs.SupportedLanguage.PYTHON
        )
        == "google.cloud.storage"
    )
    assert (
        extractor.extract_module_path(
            "google.cloud.storage.connect", cs.SupportedLanguage.PYTHON
        )
        == "google.cloud.storage"
    )
    assert (
        extractor.extract_module_path(
            "google.cloud.storage.Client", cs.SupportedLanguage.PYTHON
        )
        == "google.cloud.storage"
    )
    assert (
        extractor.extract_module_path(
            "missing_pkg.sub.func", cs.SupportedLanguage.PYTHON
        )
        == "missing_pkg.sub"
    )

    # User site-packages toggle.
    monkeypatch.undo()
    user_site = tmp_path / "user-site"
    plugins_dir = user_site / "acme_user" / "plugins"
    plugins_dir.mkdir(parents=True)
    (user_site / "acme_user" / "__init__.py").write_text("", encoding="utf-8")
    (plugins_dir / "__init__.py").write_text("", encoding="utf-8")
    (plugins_dir / "codec.py").write_text("def decode(): pass\n", encoding="utf-8")

    se._static_module_info.cache_clear()
    monkeypatch.setattr(site, "ENABLE_USER_SITE", True)
    monkeypatch.setattr(site, "getusersitepackages", lambda: str(user_site))
    assert (
        extractor.extract_module_path(
            "acme_user.plugins.codec", cs.SupportedLanguage.PYTHON
        )
        == "acme_user.plugins.codec"
    )
    monkeypatch.setattr(site, "ENABLE_USER_SITE", False)
    se._static_module_info.cache_clear()
    assert (
        extractor.extract_module_path(
            "acme_user.plugins.codec", cs.SupportedLanguage.PYTHON
        )
        == "acme_user.plugins"
    )


def test_parser_fingerprint_go_probe_sets_gotoolchain_local(tmp_path: Path) -> None:
    with patch("subprocess.run") as mock_run:
        mock_run.return_value = MagicMock(returncode=0, stdout="go version go1.26")
        ans = pf._ask_version("/usr/local/bin/go", "version", tmp_path, 2.0)

    assert ans == "go version go1.26"
    assert (
        mock_run.call_args.kwargs["env"][cs.GO_ENV_GOTOOLCHAIN]
        == cs.GO_ENV_GOTOOLCHAIN_LOCAL
    )
