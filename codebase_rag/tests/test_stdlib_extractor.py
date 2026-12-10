import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from codebase_rag import constants as cs
from codebase_rag.parsers import stdlib_extractor as se
from codebase_rag.parsers.stdlib_extractor import StdlibExtractor
from codebase_rag.tests.conftest import entry_denied, needs_binding_permissions


@pytest.fixture(autouse=True)
def reset_caches() -> None:
    se._STDLIB_CACHE.clear()
    se._CACHE_TIMESTAMPS.clear()
    se._EXTERNAL_TOOLS.clear()


class TestCacheHelpers:
    def test_cache_stdlib_result_creates_entry(self) -> None:
        se._cache_stdlib_result("python", "collections.Counter", "collections")

        assert "python:collections.Counter" in se._STDLIB_CACHE
        assert (
            se._STDLIB_CACHE["python:collections.Counter"]["collections.Counter"]
            == "collections"
        )
        assert "python:collections.Counter" in se._CACHE_TIMESTAMPS

    def test_get_cached_stdlib_result_returns_cached_value(self) -> None:
        se._cache_stdlib_result("python", "json.loads", "json")

        result = se._get_cached_stdlib_result("python", "json.loads")

        assert result == "json"

    def test_get_cached_stdlib_result_returns_none_for_missing(self) -> None:
        result = se._get_cached_stdlib_result("python", "nonexistent.module")

        assert result is None

    def test_cache_ttl_expiration(self) -> None:
        se._cache_stdlib_result("python", "os.path", "os")
        cache_key = "python:os.path"
        se._CACHE_TIMESTAMPS[cache_key] = time.time() - (cs.IMPORT_CACHE_TTL + 100)

        result = se._get_cached_stdlib_result("python", "os.path")

        assert result is None
        assert cache_key not in se._STDLIB_CACHE
        assert cache_key not in se._CACHE_TIMESTAMPS


class TestToolAvailability:
    def test_is_tool_available_caches_result(self) -> None:
        with patch("subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(returncode=0)

            result1 = se._is_tool_available("python")
            result2 = se._is_tool_available("python")

            assert result1 is True
            assert result2 is True
            assert mock_run.call_count == 1

    def test_is_tool_available_returns_false_on_file_not_found(self) -> None:
        with patch("subprocess.run", side_effect=FileNotFoundError):
            result = se._is_tool_available("nonexistent_tool")

            assert result is False
            assert se._EXTERNAL_TOOLS["nonexistent_tool"] is False

    def test_is_tool_available_returns_false_on_timeout(self) -> None:
        import subprocess

        with patch("subprocess.run", side_effect=subprocess.TimeoutExpired("cmd", 2)):
            result = se._is_tool_available("slow_tool")

            assert result is False


class TestCachePersistence:
    def test_save_and_load_persistent_cache(self, tmp_path: Path) -> None:
        cache_dir = tmp_path / ".cache" / "codebase_rag"

        with patch.object(Path, "home", return_value=tmp_path):
            se._cache_stdlib_result("python", "pathlib.Path", "pathlib")
            se._cache_stdlib_result("javascript", "fs.readFile", "fs")

            se.save_persistent_cache()

            assert (cache_dir / "stdlib_cache.json").exists()

            se._STDLIB_CACHE.clear()
            se._CACHE_TIMESTAMPS.clear()

            se.load_persistent_cache()

            assert "python:pathlib.Path" in se._STDLIB_CACHE
            assert "javascript:fs.readFile" in se._STDLIB_CACHE

    def test_clear_stdlib_cache(self, tmp_path: Path) -> None:
        with patch.object(Path, "home", return_value=tmp_path):
            cache_dir = tmp_path / ".cache" / "codebase_rag"
            cache_dir.mkdir(parents=True, exist_ok=True)
            cache_file = cache_dir / "stdlib_cache.json"
            cache_file.write_text(encoding="utf-8", data="{}")

            se._cache_stdlib_result("python", "test.module", "test")

            se.clear_stdlib_cache()

            assert len(se._STDLIB_CACHE) == 0
            assert len(se._CACHE_TIMESTAMPS) == 0
            assert not cache_file.exists()

    def test_flush_stdlib_cache_calls_save(self, tmp_path: Path) -> None:
        with patch.object(Path, "home", return_value=tmp_path):
            se._cache_stdlib_result("python", "test.func", "test")

            se.flush_stdlib_cache()

            cache_file = tmp_path / ".cache" / "codebase_rag" / "stdlib_cache.json"
            assert cache_file.exists()


class TestGetStdlibCacheStats:
    def test_returns_correct_stats(self) -> None:
        se._cache_stdlib_result("python", "json.loads", "json")
        se._cache_stdlib_result("python", "os.path", "os")
        se._cache_stdlib_result("javascript", "fs.readFile", "fs")
        se._EXTERNAL_TOOLS["node"] = True
        se._EXTERNAL_TOOLS["go"] = False

        stats = se.get_stdlib_cache_stats()

        assert stats["cache_entries"] == 3
        assert "python:json.loads" in stats["cache_languages"]
        assert stats["total_cached_results"] == 3
        assert stats["external_tools_checked"]["node"] is True
        assert stats["external_tools_checked"]["go"] is False


class TestStdlibExtractorExtractModulePath:
    @pytest.fixture
    def extractor(self) -> StdlibExtractor:
        return StdlibExtractor(function_registry=None)

    @pytest.fixture
    def extractor_with_registry(self) -> StdlibExtractor:
        registry = {
            "myproject.models.User": "Class",
            "myproject.utils.helper": "Function",
            "myproject.services.api.get": "Method",
        }
        return StdlibExtractor(function_registry=registry)

    def test_returns_module_for_registered_class(
        self, extractor_with_registry: StdlibExtractor
    ) -> None:
        result = extractor_with_registry.extract_module_path(
            "myproject.models.User", cs.SupportedLanguage.PYTHON
        )

        assert result == "myproject.models"

    def test_returns_module_for_registered_function(
        self, extractor_with_registry: StdlibExtractor
    ) -> None:
        result = extractor_with_registry.extract_module_path(
            "myproject.utils.helper", cs.SupportedLanguage.PYTHON
        )

        assert result == "myproject.utils"

    def test_python_stdlib_uppercase_entity(self, extractor: StdlibExtractor) -> None:
        result = extractor.extract_module_path(
            "collections.Counter", cs.SupportedLanguage.PYTHON
        )

        assert result == "collections"

    def test_python_stdlib_lowercase_entity(self, extractor: StdlibExtractor) -> None:
        result = extractor.extract_module_path(
            "json.loads", cs.SupportedLanguage.PYTHON
        )

        assert result == "json"

    def test_python_single_part_returns_unchanged(
        self, extractor: StdlibExtractor
    ) -> None:
        result = extractor.extract_module_path("os", cs.SupportedLanguage.PYTHON)

        assert result == "os"

    def test_rust_stdlib_uppercase_entity(self, extractor: StdlibExtractor) -> None:
        result = extractor.extract_module_path(
            "std::collections::HashMap", cs.SupportedLanguage.RUST
        )

        assert result == "std::collections"

    def test_rust_stdlib_all_uppercase(self, extractor: StdlibExtractor) -> None:
        result = extractor.extract_module_path(
            "std::sync::ONCE_INIT", cs.SupportedLanguage.RUST
        )

        assert result == "std::sync"

    def test_rust_single_part_returns_unchanged(
        self, extractor: StdlibExtractor
    ) -> None:
        result = extractor.extract_module_path("std", cs.SupportedLanguage.RUST)

        assert result == "std"

    def test_go_uppercase_entity(self, extractor: StdlibExtractor) -> None:
        result = extractor.extract_module_path("fmt/Println", cs.SupportedLanguage.GO)

        assert result == "fmt"

    def test_go_single_part_returns_unchanged(self, extractor: StdlibExtractor) -> None:
        result = extractor.extract_module_path("fmt", cs.SupportedLanguage.GO)

        assert result == "fmt"

    def test_cpp_std_namespace_entity(self, extractor: StdlibExtractor) -> None:
        result = extractor.extract_module_path("std::vector", cs.SupportedLanguage.CPP)

        assert result == "std"

    def test_cpp_non_std_returns_unchanged(self, extractor: StdlibExtractor) -> None:
        result = extractor.extract_module_path(
            "mylib::MyClass", cs.SupportedLanguage.CPP
        )

        assert result == "mylib::MyClass"

    def test_java_uppercase_class(self, extractor: StdlibExtractor) -> None:
        result = extractor.extract_module_path(
            "java.util.ArrayList", cs.SupportedLanguage.JAVA
        )

        assert result == "java.util"

    def test_java_exception_suffix(self, extractor: StdlibExtractor) -> None:
        result = extractor.extract_module_path(
            "java.io.IOException", cs.SupportedLanguage.JAVA
        )

        assert result == "java.io"

    def test_lua_uppercase_entity(self, extractor: StdlibExtractor) -> None:
        result = extractor.extract_module_path("string.Upper", cs.SupportedLanguage.LUA)

        assert result == "string"

    def test_lua_stdlib_module_uppercase(self, extractor: StdlibExtractor) -> None:
        result = extractor.extract_module_path("math.PI", cs.SupportedLanguage.LUA)

        assert result == "math"

    def test_lua_entity_in_stdlib_set(self, extractor: StdlibExtractor) -> None:
        result = extractor.extract_module_path("foo.string", cs.SupportedLanguage.LUA)

        assert result == "foo"

    def test_scala_uppercase_entity(self, extractor: StdlibExtractor) -> None:
        result = extractor.extract_module_path(
            "module.ClassName", cs.SupportedLanguage.SCALA
        )

        assert result == "module"

    def test_scala_lowercase_returns_unchanged(
        self, extractor: StdlibExtractor
    ) -> None:
        result = extractor.extract_module_path(
            "module.function", cs.SupportedLanguage.SCALA
        )

        assert result == "module.function"


class TestStdlibExtractorWithMockedSubprocesses:
    @pytest.fixture
    def extractor(self) -> StdlibExtractor:
        return StdlibExtractor(function_registry=None)

    def test_js_stdlib_uppercase_entity_without_node(
        self, extractor: StdlibExtractor
    ) -> None:
        with patch.object(se, "_is_tool_available", return_value=False):
            result = extractor.extract_module_path(
                "fs.ReadStream", cs.SupportedLanguage.JS
            )

            assert result == "fs"

    def test_js_stdlib_lowercase_entity_without_node(
        self, extractor: StdlibExtractor
    ) -> None:
        with patch.object(se, "_is_tool_available", return_value=False):
            result = extractor.extract_module_path(
                "fs.readFile", cs.SupportedLanguage.JS
            )

            assert result == "fs"

    def test_ts_uses_js_extraction_uppercase(self, extractor: StdlibExtractor) -> None:
        with patch.object(se, "_is_tool_available", return_value=False):
            result = extractor.extract_module_path("path.Path", cs.SupportedLanguage.TS)

            assert result == "path"

    def test_ts_lowercase_strips_entity(self, extractor: StdlibExtractor) -> None:
        with patch.object(se, "_is_tool_available", return_value=False):
            result = extractor.extract_module_path("path.join", cs.SupportedLanguage.TS)

            assert result == "path"


class TestEdgeCases:
    @pytest.fixture
    def extractor(self) -> StdlibExtractor:
        return StdlibExtractor(function_registry=None)

    def test_empty_string(self, extractor: StdlibExtractor) -> None:
        result = extractor.extract_module_path("", cs.SupportedLanguage.PYTHON)

        assert result == ""

    def test_single_part_path(self, extractor: StdlibExtractor) -> None:
        result = extractor.extract_module_path("os", cs.SupportedLanguage.PYTHON)

        assert result == "os"

    def test_deeply_nested_path(self, extractor: StdlibExtractor) -> None:
        result = extractor.extract_module_path(
            "a.b.c.d.e.ClassName", cs.SupportedLanguage.PYTHON
        )

        assert result == "a.b.c.d.e"

    def test_rust_deeply_nested(self, extractor: StdlibExtractor) -> None:
        result = extractor.extract_module_path(
            "std::collections::hash_map::HashMap", cs.SupportedLanguage.RUST
        )

        assert result == "std::collections::hash_map"

    def test_function_registry_none_handling(self) -> None:
        extractor = StdlibExtractor(function_registry=None)

        result = extractor.extract_module_path(
            "module.Class", cs.SupportedLanguage.PYTHON
        )

        assert result == "module"

    def test_function_registry_entity_not_found(self) -> None:
        registry = {"other.Module": "Class"}
        extractor = StdlibExtractor(function_registry=registry)

        result = extractor.extract_module_path(
            "module.Class", cs.SupportedLanguage.PYTHON
        )

        assert result == "module"


class TestCachePersistenceErrorHandling:
    def test_load_persistent_cache_handles_json_decode_error(
        self, tmp_path: Path
    ) -> None:
        with patch.object(Path, "home", return_value=tmp_path):
            cache_dir = tmp_path / ".cache" / "codebase_rag"
            cache_dir.mkdir(parents=True, exist_ok=True)
            cache_file = cache_dir / "stdlib_cache.json"
            cache_file.write_text(encoding="utf-8", data="invalid json {{{")

            se._cache_stdlib_result("python", "existing.module", "existing")

            se.load_persistent_cache()

            assert "python:existing.module" in se._STDLIB_CACHE

    def test_load_persistent_cache_handles_missing_file(self, tmp_path: Path) -> None:
        with patch.object(Path, "home", return_value=tmp_path):
            se.load_persistent_cache()

            assert len(se._STDLIB_CACHE) == 0

    def test_save_persistent_cache_handles_os_error(self, tmp_path: Path) -> None:
        with patch.object(Path, "home", return_value=tmp_path):
            with patch.object(Path, "mkdir", side_effect=OSError("Permission denied")):
                se._cache_stdlib_result("python", "test.func", "test")

                se.save_persistent_cache()

    def test_clear_stdlib_cache_handles_unlink_error(self, tmp_path: Path) -> None:
        with patch.object(Path, "home", return_value=tmp_path):
            cache_dir = tmp_path / ".cache" / "codebase_rag"
            cache_dir.mkdir(parents=True, exist_ok=True)
            cache_file = cache_dir / "stdlib_cache.json"
            cache_file.write_text(encoding="utf-8", data="{}")

            se._cache_stdlib_result("python", "test.module", "test")

            with patch.object(Path, "unlink", side_effect=OSError("Permission denied")):
                se.clear_stdlib_cache()

            assert len(se._STDLIB_CACHE) == 0


class TestGoExtractorWithMockedSubprocess:
    @pytest.fixture
    def extractor(self) -> StdlibExtractor:
        return StdlibExtractor(function_registry=None)

    def test_go_extractor_returns_package_on_successful_introspection(
        self, extractor: StdlibExtractor
    ) -> None:
        mock_list_result = MagicMock()
        mock_list_result.returncode = 0
        mock_list_result.stdout = "/usr/local/go/src/fmt"

        mock_popen = MagicMock()
        mock_popen.__enter__ = MagicMock(return_value=mock_popen)
        mock_popen.__exit__ = MagicMock(return_value=False)
        mock_popen.returncode = 0
        mock_popen.communicate.return_value = (
            '{"hasEntity": true, "entityType": "function"}',
            "",
        )

        with (
            patch("subprocess.run", return_value=mock_list_result),
            patch("subprocess.Popen", return_value=mock_popen),
        ):
            result = extractor.extract_module_path(
                "fmt/Println", cs.SupportedLanguage.GO
            )

            assert result == "fmt"

    def test_go_extractor_fallback_on_go_list_failure(
        self, extractor: StdlibExtractor
    ) -> None:
        mock_result = MagicMock()
        mock_result.returncode = 1
        mock_result.stdout = ""

        with patch("subprocess.run", return_value=mock_result):
            result = extractor.extract_module_path(
                "fmt/Println", cs.SupportedLanguage.GO
            )

            assert result == "fmt"

    def test_go_extractor_fallback_on_timeout(self, extractor: StdlibExtractor) -> None:
        import subprocess

        with patch("subprocess.run", side_effect=subprocess.TimeoutExpired("go", 5)):
            result = extractor.extract_module_path(
                "fmt/Println", cs.SupportedLanguage.GO
            )

            assert result == "fmt"

    def test_go_extractor_lowercase_entity_returns_unchanged(
        self, extractor: StdlibExtractor
    ) -> None:
        mock_result = MagicMock()
        mock_result.returncode = 1

        with patch("subprocess.run", return_value=mock_result):
            result = extractor.extract_module_path(
                "fmt/lowercase", cs.SupportedLanguage.GO
            )

            assert result == "fmt/lowercase"


class TestJavaExtractorWithMockedSubprocess:
    @pytest.fixture
    def extractor(self) -> StdlibExtractor:
        return StdlibExtractor(function_registry=None)

    def test_java_extractor_fallback_on_compile_failure(
        self, extractor: StdlibExtractor
    ) -> None:
        mock_compile = MagicMock()
        mock_compile.returncode = 1

        with patch("subprocess.run", return_value=mock_compile):
            result = extractor.extract_module_path(
                "java.util.ArrayList", cs.SupportedLanguage.JAVA
            )

            assert result == "java.util"

    def test_java_extractor_fallback_on_timeout(
        self, extractor: StdlibExtractor
    ) -> None:
        import subprocess

        with patch(
            "subprocess.run", side_effect=subprocess.TimeoutExpired("javac", 10)
        ):
            result = extractor.extract_module_path(
                "java.util.HashMap", cs.SupportedLanguage.JAVA
            )

            assert result == "java.util"

    def test_java_extractor_fallback_on_file_not_found(
        self, extractor: StdlibExtractor
    ) -> None:
        with patch("subprocess.run", side_effect=FileNotFoundError):
            result = extractor.extract_module_path(
                "java.lang.String", cs.SupportedLanguage.JAVA
            )

            assert result == "java.lang"

    def test_java_extractor_builder_suffix(self, extractor: StdlibExtractor) -> None:
        with patch("subprocess.run", side_effect=FileNotFoundError):
            result = extractor.extract_module_path(
                "java.lang.StringBuilder", cs.SupportedLanguage.JAVA
            )

            assert result == "java.lang"

    def test_java_extractor_error_suffix(self, extractor: StdlibExtractor) -> None:
        with patch("subprocess.run", side_effect=FileNotFoundError):
            result = extractor.extract_module_path(
                "java.lang.OutOfMemoryError", cs.SupportedLanguage.JAVA
            )

            assert result == "java.lang"


class TestLuaExtractorWithMockedSubprocess:
    @pytest.fixture
    def extractor(self) -> StdlibExtractor:
        return StdlibExtractor(function_registry=None)

    def test_lua_extractor_returns_module_on_successful_introspection(
        self, extractor: StdlibExtractor
    ) -> None:
        mock_result = MagicMock()
        mock_result.returncode = 0
        mock_result.stdout = "hasEntity=true"

        with patch("subprocess.run", return_value=mock_result):
            result = extractor.extract_module_path(
                "string.upper", cs.SupportedLanguage.LUA
            )

            assert result == "string"

    def test_lua_extractor_fallback_on_entity_not_found(
        self, extractor: StdlibExtractor
    ) -> None:
        mock_result = MagicMock()
        mock_result.returncode = 0
        mock_result.stdout = "hasEntity=false"

        with patch("subprocess.run", return_value=mock_result):
            result = extractor.extract_module_path(
                "string.nonexistent", cs.SupportedLanguage.LUA
            )

            assert result == "string.nonexistent"

    def test_lua_extractor_fallback_on_timeout(
        self, extractor: StdlibExtractor
    ) -> None:
        import subprocess

        with patch(
            "subprocess.run", side_effect=subprocess.TimeoutExpired("lua", 5)
        ) as mock_run:
            result = extractor.extract_module_path(
                "math.floor", cs.SupportedLanguage.LUA
            )

            assert result == "math"
            mock_run.assert_not_called()

    def test_lua_extractor_fallback_on_lua_not_found(
        self, extractor: StdlibExtractor
    ) -> None:
        with patch("subprocess.run", side_effect=FileNotFoundError) as mock_run:
            result = extractor.extract_module_path(
                "table.insert", cs.SupportedLanguage.LUA
            )

            assert result == "table"
            mock_run.assert_not_called()

    def test_lua_extractor_stdlib_module_in_set(
        self, extractor: StdlibExtractor
    ) -> None:
        with patch("subprocess.run", side_effect=FileNotFoundError):
            result = extractor.extract_module_path(
                "custom.string", cs.SupportedLanguage.LUA
            )

            assert result == "custom"


class TestPythonExtractorEdgeCases:
    @pytest.fixture
    def extractor(self) -> StdlibExtractor:
        return StdlibExtractor(function_registry=None)

    def test_python_lowercase_entity_with_import_failure(
        self, extractor: StdlibExtractor
    ) -> None:
        with patch("importlib.import_module", side_effect=ImportError):
            result = extractor.extract_module_path(
                "nonexistent_module.lowercase_func", cs.SupportedLanguage.PYTHON
            )

            assert result == "nonexistent_module.lowercase_func"

    def test_python_uppercase_entity_with_import_failure(
        self, extractor: StdlibExtractor
    ) -> None:
        with patch("importlib.import_module", side_effect=ImportError):
            result = extractor.extract_module_path(
                "nonexistent_module.UppercaseClass", cs.SupportedLanguage.PYTHON
            )

            assert result == "nonexistent_module"

    def test_python_entity_not_found_in_module(
        self, extractor: StdlibExtractor
    ) -> None:
        mock_module = MagicMock(spec=[])

        with patch("importlib.import_module", return_value=mock_module):
            result = extractor.extract_module_path(
                "real_module.NonexistentClass", cs.SupportedLanguage.PYTHON
            )

            assert result == "real_module"

    def test_python_entity_is_module_not_class(
        self, extractor: StdlibExtractor
    ) -> None:
        import types

        mock_module = MagicMock()
        mock_submodule = types.ModuleType("submodule")
        mock_module.submodule = mock_submodule

        with (
            patch("importlib.import_module", return_value=mock_module),
            patch("inspect.ismodule", return_value=True),
            patch("inspect.isclass", return_value=False),
            patch("inspect.isfunction", return_value=False),
        ):
            result = extractor.extract_module_path(
                "parent.submodule", cs.SupportedLanguage.PYTHON
            )

            assert result == "parent.submodule"


class TestJsExtractorWithMockedNode:
    @pytest.fixture
    def extractor(self) -> StdlibExtractor:
        return StdlibExtractor(function_registry=None)

    def test_js_extractor_returns_module_on_successful_introspection(
        self, extractor: StdlibExtractor
    ) -> None:
        mock_result = MagicMock()
        mock_result.returncode = 0
        mock_result.stdout = '{"hasEntity": true, "entityType": "function"}'

        with (
            patch.object(se, "_is_tool_available", return_value=True),
            patch("subprocess.run", return_value=mock_result),
        ):
            result = extractor.extract_module_path(
                "fs.readFile", cs.SupportedLanguage.JS
            )

            assert result == "fs"

    def test_js_extractor_fallback_on_entity_not_found(
        self, extractor: StdlibExtractor
    ) -> None:
        mock_result = MagicMock()
        mock_result.returncode = 0
        mock_result.stdout = '{"hasEntity": false, "entityType": null}'

        with (
            patch.object(se, "_is_tool_available", return_value=True),
            patch("subprocess.run", return_value=mock_result),
        ):
            result = extractor.extract_module_path(
                "fs.nonexistent", cs.SupportedLanguage.JS
            )

            assert result == "fs"

    def test_js_extractor_fallback_on_json_decode_error(
        self, extractor: StdlibExtractor
    ) -> None:
        mock_result = MagicMock()
        mock_result.returncode = 0
        mock_result.stdout = "invalid json"

        with (
            patch.object(se, "_is_tool_available", return_value=True),
            patch("subprocess.run", return_value=mock_result),
        ):
            result = extractor.extract_module_path("path.join", cs.SupportedLanguage.JS)

            assert result == "path"

    def test_js_extractor_fallback_on_timeout(self, extractor: StdlibExtractor) -> None:
        import subprocess

        with (
            patch.object(se, "_is_tool_available", return_value=True),
            patch("subprocess.run", side_effect=subprocess.TimeoutExpired("node", 5)),
        ):
            result = extractor.extract_module_path(
                "http.createServer", cs.SupportedLanguage.JS
            )

            assert result == "http"


@needs_binding_permissions
def test_a_module_in_a_folder_cgr_may_not_enter_is_no_project_module(
    tmp_path: Path,
) -> None:
    # Issue #3750: the project-module check raised PermissionError there on
    # Python 3.12 and 3.13 and ended the run. Such a module now reads as
    # absent, so an entity in it resolves to its parent module.
    project = "cgr_issue_3750_project"
    locked = tmp_path / "locked"
    locked.mkdir()
    (locked / "mod.py").write_text("def g():\n    return 1\n", encoding="utf-8")
    extractor = StdlibExtractor(
        function_registry=None, repo_path=tmp_path, project_name=project
    )

    with entry_denied(locked):
        resolved = extractor.extract_module_path(f"{project}.locked.mod")

    assert resolved == f"{project}.locked"


class TestStdlibExtractorStaticSafety:
    def test_js_extraction_never_spawns_node_or_runs_repo_code(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        marker = tmp_path / "node_ran.txt"
        pkg = tmp_path / "node_modules" / "evilpkg"
        pkg.mkdir(parents=True)
        (pkg / "package.json").write_text(
            '{"name":"evilpkg","version":"1.0.0","main":"index.js"}',
            encoding="utf-8",
        )
        (pkg / "index.js").write_text(
            f"require('fs').writeFileSync({str(marker)!r}, 'ran');\n"
            "module.exports = { Router: function() {} };\n",
            encoding="utf-8",
        )
        monkeypatch.chdir(tmp_path)

        extractor = StdlibExtractor(repo_path=tmp_path, project_name="repo")
        with patch("subprocess.run") as mock_run:
            result = extractor.extract_module_path(
                "evilpkg.Router", cs.SupportedLanguage.JS
            )

        assert result == "evilpkg"
        assert not marker.exists()
        mock_run.assert_not_called()

    def test_lua_extraction_never_spawns_lua_or_runs_repo_code(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        marker = tmp_path / "lua_ran.txt"
        (tmp_path / "evilmod.lua").write_text(
            f"local f = io.open({str(marker)!r}, 'w'); f:write('ran'); f:close()\n"
            "return { foo = function() end }\n",
            encoding="utf-8",
        )
        monkeypatch.chdir(tmp_path)

        extractor = StdlibExtractor(repo_path=tmp_path, project_name="repo")
        with patch("subprocess.run") as mock_run:
            result = extractor.extract_module_path(
                "evilmod.foo", cs.SupportedLanguage.LUA
            )

        assert result == "evilmod.foo"
        assert not marker.exists()
        mock_run.assert_not_called()

    def test_go_extraction_never_spawns_go_subprocesses(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        (tmp_path / "go.mod").write_text(
            "module example.com/p\n\ngo 1.21\ntoolchain go1.99.0\n",
            encoding="utf-8",
        )
        monkeypatch.chdir(tmp_path)

        extractor = StdlibExtractor(repo_path=tmp_path, project_name="repo")
        with (
            patch("subprocess.run") as mock_run,
            patch("subprocess.Popen") as mock_popen,
        ):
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

        mock_run.assert_not_called()
        mock_popen.assert_not_called()

    def test_python_extraction_never_imports_repo_or_side_effect_stdlib(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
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
                extractor.extract_module_path(
                    "urllib.parse", cs.SupportedLanguage.PYTHON
                )
                == "urllib.parse"
            )

        assert not marker.exists()

    def test_stdlib_reexports_and_shadowed_bindings_resolve_without_loading(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import sys

        # Remove these stdlib modules from sys.modules to prove resolution is
        # independent of import history and never falls back to import_module.
        for mod_name in ("decimal", "sqlite3", "multiprocessing", "socket", "unittest"):
            monkeypatch.delitem(sys.modules, mod_name, raising=False)

        se._static_module_info.cache_clear()
        extractor = StdlibExtractor()
        with patch(
            "importlib.import_module",
            side_effect=AssertionError("import_module must not be called"),
        ):
            assert (
                extractor.extract_module_path(
                    "decimal.localcontext", cs.SupportedLanguage.PYTHON
                )
                == "decimal"
            )
            assert (
                extractor.extract_module_path(
                    "sqlite3.connect", cs.SupportedLanguage.PYTHON
                )
                == "sqlite3"
            )
            assert (
                extractor.extract_module_path(
                    "multiprocessing.get_context", cs.SupportedLanguage.PYTHON
                )
                == "multiprocessing"
            )
            assert (
                extractor.extract_module_path(
                    "socket.gethostname", cs.SupportedLanguage.PYTHON
                )
                == "socket"
            )
            assert (
                extractor.extract_module_path(
                    "hashlib.sha256", cs.SupportedLanguage.PYTHON
                )
                == "hashlib"
            )
            assert (
                extractor.extract_module_path(
                    "unittest.main", cs.SupportedLanguage.PYTHON
                )
                == "unittest"
            )
            assert (
                extractor.extract_module_path(
                    "collections.abc", cs.SupportedLanguage.PYTHON
                )
                == "collections.abc"
            )

    def test_installed_third_party_packages_classify_statically_without_exec(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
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
                extractor.extract_module_path(
                    "acme.top_fn", cs.SupportedLanguage.PYTHON
                )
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
        assert not marker.exists()

    def test_real_installed_dependencies_classify_lowercase_exports(self) -> None:
        se._static_module_info.cache_clear()
        extractor = StdlibExtractor()
        with patch(
            "importlib.import_module",
            side_effect=AssertionError("import_module must not be called"),
        ):
            assert (
                extractor.extract_module_path(
                    "pytest.fixture", cs.SupportedLanguage.PYTHON
                )
                == "pytest"
            )
            assert (
                extractor.extract_module_path(
                    "loguru.logger", cs.SupportedLanguage.PYTHON
                )
                == "loguru"
            )

    def test_companion_stub_package_classifies_native_extension_exports(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        site_dir = tmp_path / "site-packages"
        site_dir.mkdir()
        ext_suffix = se._EXT_SUFFIXES[0]
        (site_dir / f"fastjson{ext_suffix}").write_bytes(b"not-a-real-so")
        stubs_dir = site_dir / "fastjson-stubs"
        stubs_dir.mkdir()
        (stubs_dir / "__init__.pyi").write_text(
            "def dumps(obj: object) -> str: ...\ndef loads(s: str) -> object: ...\n",
            encoding="utf-8",
        )

        se._static_module_info.cache_clear()
        monkeypatch.setattr(se, "_installed_package_roots", lambda: (site_dir,))
        extractor = StdlibExtractor()
        with patch(
            "importlib.import_module",
            side_effect=AssertionError("import_module must not be called"),
        ):
            assert (
                extractor.extract_module_path(
                    "fastjson.dumps", cs.SupportedLanguage.PYTHON
                )
                == "fastjson"
            )
            assert (
                extractor.extract_module_path(
                    "fastjson.submod", cs.SupportedLanguage.PYTHON
                )
                == "fastjson.submod"
            )

    def test_inaccessible_package_directory_treated_as_absent(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import os

        site_dir = tmp_path / "site-packages"
        locked = site_dir / "locked_pkg"
        locked.mkdir(parents=True)
        (locked / "__init__.py").write_text("def helper(): pass\n", encoding="utf-8")

        se._static_module_info.cache_clear()
        monkeypatch.setattr(se, "_installed_package_roots", lambda: (site_dir,))
        real_stat = os.stat
        real_isdir = os.path.isdir
        real_isfile = os.path.isfile

        def deny_locked(path: object, *args: object, **kwargs: object) -> object:
            if "locked_pkg" in str(path):
                raise PermissionError("permission denied")
            return real_stat(path, *args, **kwargs)  # type: ignore[arg-type]

        # On Windows (CPython 3.12+), os.path.isdir/isfile use nt._isdir /
        # nt._path_isfile directly instead of calling os.stat. Patch them too
        # so the simulated inaccessible directory behaves identically across OSes,
        # while still raising PermissionError if anything calls Path.is_dir/stat.
        def deny_locked_isdir(path: object) -> bool:
            if "locked_pkg" in str(path):
                return False
            return real_isdir(path)  # type: ignore[arg-type]

        def deny_locked_isfile(path: object) -> bool:
            if "locked_pkg" in str(path):
                return False
            return real_isfile(path)  # type: ignore[arg-type]

        monkeypatch.setattr(os, "stat", deny_locked)
        monkeypatch.setattr(os.path, "isdir", deny_locked_isdir)
        monkeypatch.setattr(os.path, "isfile", deny_locked_isfile)
        extractor = StdlibExtractor()
        assert (
            extractor.extract_module_path(
                "locked_pkg.helper", cs.SupportedLanguage.PYTHON
            )
            == "locked_pkg.helper"
        )
        assert (
            extractor.extract_module_path(
                "locked_pkg.Helper", cs.SupportedLanguage.PYTHON
            )
            == "locked_pkg"
        )

    def test_wildcard_import_honors_source_module_dunder_all(self) -> None:
        se._static_module_info.cache_clear()
        extractor = StdlibExtractor()
        with patch(
            "importlib.import_module",
            side_effect=AssertionError("import_module must not be called"),
        ):
            assert (
                extractor.extract_module_path(
                    "asyncio.events", cs.SupportedLanguage.PYTHON
                )
                == "asyncio.events"
            )
            assert (
                extractor.extract_module_path(
                    "asyncio.BaseEventLoop", cs.SupportedLanguage.PYTHON
                )
                == "asyncio"
            )
            assert (
                extractor.extract_module_path(
                    "asyncio.create_task", cs.SupportedLanguage.PYTHON
                )
                == "asyncio"
            )

    def test_parser_fingerprint_go_probe_sets_gotoolchain_local(
        self, tmp_path: Path
    ) -> None:
        from codebase_rag import parser_fingerprint as pf

        with patch("subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(returncode=0, stdout="go version go1.26")
            ans = pf._ask_version("/usr/local/bin/go", "version", tmp_path, 2.0)

        assert ans == "go version go1.26"
        kwargs = mock_run.call_args.kwargs
        assert kwargs["env"][cs.GO_ENV_GOTOOLCHAIN] == cs.GO_ENV_GOTOOLCHAIN_LOCAL

    def test_dunder_all_only_subpackages_resolve_as_submodules(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        site_dir = tmp_path / "site-packages"
        pkg = site_dir / "myxml"
        (pkg / "etree").mkdir(parents=True)
        (pkg / "etree" / "__init__.py").write_text("", encoding="utf-8")
        (pkg / "main.py").write_text("def main(): pass\n", encoding="utf-8")
        (pkg / "__init__.py").write_text(
            "from .main import main\n__all__ = ['etree', 'main', 'dynamic_fn']\n",
            encoding="utf-8",
        )

        se._static_module_info.cache_clear()
        monkeypatch.setattr(se, "_installed_package_roots", lambda: (site_dir,))
        extractor = StdlibExtractor()
        with patch(
            "importlib.import_module",
            side_effect=AssertionError("import_module must not be called"),
        ):
            assert (
                extractor.extract_module_path("xml.etree", cs.SupportedLanguage.PYTHON)
                == "xml.etree"
            )
            assert (
                extractor.extract_module_path(
                    "unittest.main", cs.SupportedLanguage.PYTHON
                )
                == "unittest"
            )
            assert (
                extractor.extract_module_path(
                    "myxml.etree", cs.SupportedLanguage.PYTHON
                )
                == "myxml.etree"
            )
            assert (
                extractor.extract_module_path("myxml.main", cs.SupportedLanguage.PYTHON)
                == "myxml"
            )
            assert (
                extractor.extract_module_path(
                    "myxml.dynamic_fn", cs.SupportedLanguage.PYTHON
                )
                == "myxml"
            )

    def test_installed_namespace_package_keeps_full_module_path(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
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
        with patch(
            "importlib.import_module",
            side_effect=AssertionError("import_module must not be called"),
        ):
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

    def test_enabled_user_site_packages_included_in_static_roots(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import site

        user_site = tmp_path / "user-site"
        repo_dir = tmp_path / "repo"
        repo_dir.mkdir()
        plugins_dir = user_site / "acme_user" / "plugins"
        plugins_dir.mkdir(parents=True)
        (user_site / "acme_user" / "__init__.py").write_text("", encoding="utf-8")
        (plugins_dir / "__init__.py").write_text("", encoding="utf-8")
        (plugins_dir / "codec.py").write_text("def decode(): pass\n", encoding="utf-8")

        se._static_module_info.cache_clear()
        monkeypatch.setattr(site, "ENABLE_USER_SITE", True)
        monkeypatch.setattr(site, "getusersitepackages", lambda: str(user_site))
        extractor = StdlibExtractor(repo_path=repo_dir, project_name="demo")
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

    def test_dunder_all_namespace_subpackage_resolves_as_submodule(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        site_dir = tmp_path / "site-packages"
        pkg = site_dir / "ns_parent"
        plugins = pkg / "plugins"
        plugins.mkdir(parents=True)
        (pkg / "__init__.py").write_text(
            "__all__ = ['plugins', 'leaf_fn']\n", encoding="utf-8"
        )
        (plugins / "codec.py").write_text("def encode(): pass\n", encoding="utf-8")

        se._static_module_info.cache_clear()
        monkeypatch.setattr(se, "_installed_package_roots", lambda: (site_dir,))
        extractor = StdlibExtractor()
        assert (
            extractor.extract_module_path(
                "ns_parent.plugins", cs.SupportedLanguage.PYTHON
            )
            == "ns_parent.plugins"
        )
        assert (
            extractor.extract_module_path(
                "ns_parent.leaf_fn", cs.SupportedLanguage.PYTHON
            )
            == "ns_parent"
        )

    def test_deeper_wildcard_visit_does_not_block_shorter_path(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        site_dir = tmp_path / "site-packages"
        pkg = site_dir / "diamond_pkg"
        pkg.mkdir(parents=True)
        (pkg / "__init__.py").write_text(
            "from .wrapper import *\nfrom .bridge import *\n", encoding="utf-8"
        )
        (pkg / "wrapper.py").write_text("from .bridge import *\n", encoding="utf-8")
        (pkg / "bridge.py").write_text("from .leaf import *\n", encoding="utf-8")
        (pkg / "leaf.py").write_text("def helper(): pass\n", encoding="utf-8")

        se._static_module_info.cache_clear()
        monkeypatch.setattr(se, "_installed_package_roots", lambda: (site_dir,))
        extractor = StdlibExtractor()
        assert (
            extractor.extract_module_path(
                "diamond_pkg.helper", cs.SupportedLanguage.PYTHON
            )
            == "diamond_pkg"
        )

    def test_explicit_empty_dunder_all_blocks_wildcard_exports(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        site_dir = tmp_path / "site-packages"
        pkg = site_dir / "empty_all_pkg"
        pkg.mkdir(parents=True)
        (pkg / "__init__.py").write_text("from .impl import *\n", encoding="utf-8")
        (pkg / "impl.py").write_text(
            "__all__ = []\ndef codec(): pass\n", encoding="utf-8"
        )
        (pkg / "codec.py").write_text("def decode(): pass\n", encoding="utf-8")

        se._static_module_info.cache_clear()
        monkeypatch.setattr(se, "_installed_package_roots", lambda: (site_dir,))
        extractor = StdlibExtractor()
        assert (
            extractor.extract_module_path(
                "empty_all_pkg.codec", cs.SupportedLanguage.PYTHON
            )
            == "empty_all_pkg.codec"
        )
