from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest
import tree_sitter_python as tsp
from tree_sitter import Language, Parser

from codebase_rag import constants as cs
from codebase_rag.graph_updater import FunctionRegistryTrie, GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.parsers import import_processor as import_processor_module
from codebase_rag.parsers.import_processor import ImportProcessor


def _capturing_ingestor() -> MagicMock:
    ingestor = MagicMock()
    ingestor.nodes_created: list[tuple] = []
    ingestor.ensure_node_batch = MagicMock(
        side_effect=lambda label, props: ingestor.nodes_created.append(
            (label, dict(props))
        )
    )
    ingestor.ensure_relationship_batch = MagicMock()
    return ingestor


def test_python_alias_imports_and_empty_resolution(tmp_path: Path) -> None:
    repo = tmp_path / "test"
    for rel in (
        "module/__init__.py",
        "utils/__init__.py",
        "utils/helper.py",
        "data/__init__.py",
    ):
        p = repo / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.touch()

    parsers, queries = load_parsers()
    updater = GraphUpdater(
        ingestor=MagicMock(), repo_path=repo, parsers=parsers, queries=queries
    )
    ip = updater.factory.import_processor
    for method in (
        "_parse_python_imports",
        "_parse_js_ts_imports",
        "_parse_java_imports",
        "_parse_rust_imports",
        "_parse_go_imports",
        "_parse_generic_imports",
        "_resolve_relative_import",
    ):
        assert callable(getattr(ip, method))

    updater.function_registry = FunctionRegistryTrie()
    assert (
        updater.factory.call_processor._resolver.resolve_function_call(
            "nonexistent", "test.module"
        )
        is None
    )

    parser = Parser(Language(tsp.language()))
    module_qn = "test.project.main"
    for stmt, expected in (
        ("import module as alias", {"alias": "test.module"}),
        ("import utils.helper as helper", {"helper": "test.utils.helper"}),
        ("from utils import func as helper", {"helper": "test.utils.func"}),
        ("from data import Class as DataClass", {"DataClass": "test.data.Class"}),
        (
            "from module import func, Class as MyClass",
            {"func": "test.module.func", "MyClass": "test.module.Class"},
        ),
        (
            "from utils import process, transform as convert",
            {"process": "test.utils.process", "convert": "test.utils.transform"},
        ),
    ):
        ip.import_mapping[module_qn] = {}
        node = parser.parse(stmt.encode("utf-8")).root_node.children[0]
        if node.type == "import_statement":
            ip._handle_python_import_statement(node, module_qn)
        else:
            ip._handle_python_import_from_statement(node, module_qn)
        for local, full in expected.items():
            assert ip.import_mapping[module_qn][local] == full, stmt


def test_stdlib_cache_utilities_and_del_safety(monkeypatch: pytest.MonkeyPatch) -> None:
    ip = ImportProcessor(
        repo_path=Path("/test"),
        project_name="test_project",
        ingestor=None,
        function_registry=None,
    )
    assert isinstance(ImportProcessor.get_stdlib_cache_stats(), dict)
    ImportProcessor.clear_stdlib_cache()
    ImportProcessor.flush_stdlib_cache()
    assert isinstance(ImportProcessor.get_stdlib_cache_stats(), dict)

    monkeypatch.setattr(
        import_processor_module,
        "save_persistent_cache",
        lambda: (_ for _ in ()).throw(OSError("disk full")),
    )
    ip.__del__()


def test_import_processor_del_inside_loguru_sink_does_not_reenter_logger(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """GC running ImportProcessor.__del__ while loguru holds its handler lock must not error."""
    from unittest.mock import patch

    from loguru import logger

    from codebase_rag.parsers import stdlib_extractor as se

    with patch.object(Path, "home", return_value=tmp_path):
        ip = ImportProcessor(
            repo_path=tmp_path,
            project_name="test_project",
            ingestor=None,
            function_registry=None,
        )
        capsys.readouterr()

        calls = 0

        def sink(_message: object) -> None:
            nonlocal calls
            if calls == 0:
                calls += 1
                ip.__del__()
            elif calls == 1:
                calls += 1
                with monkeypatch.context() as mp:
                    mp.setattr(
                        se,
                        "_write_persistent_cache",
                        lambda: (_ for _ in ()).throw(OSError("read-only")),
                    )
                    ip.__del__()

        sink_id = logger.add(sink, level="DEBUG")
        try:
            logger.debug("trigger gc finalizer success during emit")
            logger.debug("trigger gc finalizer OSError during emit")
        finally:
            logger.remove(sink_id)

        assert calls == 2
        assert (tmp_path / cs.IMPORT_CACHE_DIR / cs.IMPORT_CACHE_FILE).exists()
        assert "Logging error in Loguru Handler" not in capsys.readouterr().err


def test_external_module_nodes_and_project_prefix_matching() -> None:
    ing = _capturing_ingestor()
    ip = ImportProcessor(
        repo_path=Path("/tmp/myapp"),
        project_name="myapp",
        ingestor=ing,
        function_registry=None,
    )

    assert (
        ip._resolve_module_path("java.util.List", cs.SupportedLanguage.JAVA)
        == "java.util"
    )
    assert ing.nodes_created[-1][0] == cs.NodeLabel.EXTERNAL_MODULE
    assert ing.nodes_created[-1][1][cs.KEY_QUALIFIED_NAME] == "java.util"
    assert ing.nodes_created[-1][1][cs.KEY_NAME] == "util"

    assert (
        ip._resolve_rust_import_path("std::collections::HashMap") == "std::collections"
    )
    assert ing.nodes_created[-1][0] == cs.NodeLabel.EXTERNAL_MODULE
    assert ing.nodes_created[-1][1][cs.KEY_QUALIFIED_NAME] == "std::collections"
    assert ing.nodes_created[-1][1][cs.KEY_NAME] == "collections"

    # Project prefix requires dot boundary (`myapp_v2` is external, `myapp.` is internal).
    before = len(ing.nodes_created)
    assert (
        ip._resolve_module_path("myapp_v2.utils.Helper", cs.SupportedLanguage.JAVA)
        == "myapp_v2.utils"
    )
    assert len(ing.nodes_created) == before + 1
    assert (
        ip._resolve_module_path("myapp.utils.Helper", cs.SupportedLanguage.JAVA)
        == "myapp.utils.Helper"
    )
    assert len(ing.nodes_created) == before + 1


def test_rust_crate_and_js_internal_module_resolution(tmp_path: Path) -> None:
    # Rust crate:: with src/ and without src/.
    r1 = tmp_path / "with_src"
    (r1 / "src" / "subdir").mkdir(parents=True)
    (r1 / "src" / "lib.rs").touch()
    (r1 / "src" / "utils.rs").touch()
    ip1 = ImportProcessor(
        repo_path=r1, project_name="test_project", ingestor=None, function_registry=None
    )
    assert (
        ip1._rewrite_rust_local_use_path(
            "crate::utils::helper", module_qn="test_project.src.subdir.nested"
        )
        == "test_project.src.utils.helper"
    )

    r2 = tmp_path / "no_src"
    (r2 / "crates" / "core" / "flags").mkdir(parents=True)
    (r2 / "crates" / "core" / "main.rs").touch()
    ip2 = ImportProcessor(
        repo_path=r2, project_name="test_project", ingestor=None, function_registry=None
    )
    assert (
        ip2._rewrite_rust_local_use_path(
            "crate::flags::Flag", module_qn="test_project.crates.core.flags.defs"
        )
        == "test_project.crates.core.flags.Flag"
    )

    # JS internal module resolution: file extension, index.ts, index.js, missing fallback.
    r3 = tmp_path / "js"
    (r3 / "components").mkdir(parents=True)
    (r3 / "components" / "Button.ts").touch()
    (r3 / "components" / "index.ts").touch()
    (r3 / "utils").mkdir()
    (r3 / "utils" / "index.js").touch()
    ip3 = ImportProcessor(
        repo_path=r3, project_name="myproject", ingestor=None, function_registry=None
    )
    assert (
        ip3._resolve_js_internal_module("myproject.components.Button.x")
        == "myproject.components.Button"
    )
    assert (
        ip3._resolve_js_internal_module("myproject.components.Other")
        == "myproject.components"
    )
    assert (
        ip3._resolve_js_internal_module("myproject.utils.helper") == "myproject.utils"
    )
    assert (
        ip3._resolve_js_internal_module("myproject.nonexistent.thing")
        == "myproject.nonexistent.thing"
    )


def test_local_module_and_java_import_caches(tmp_path: Path) -> None:
    (tmp_path / "utils").mkdir()
    (tmp_path / "utils" / "__init__.py").touch()
    (tmp_path / "helpers.py").touch()
    (tmp_path / "services").mkdir()
    (tmp_path / "com").mkdir()

    p1 = ImportProcessor(
        repo_path=tmp_path, project_name="p1", ingestor=None, function_registry=None
    )
    p2 = ImportProcessor(
        repo_path=tmp_path, project_name="p2", ingestor=None, function_registry=None
    )

    assert p1._is_local_module("utils") is True
    assert p1._is_local_module("helpers") is True
    assert p1._is_local_module("services") is True
    assert p1._is_local_module("nonexistent") is False

    for _ in range(3):
        p1._is_local_module("utils")
    assert p1._is_local_module_cached.cache_info().hits >= 3
    assert p2._is_local_module_cached.cache_info().hits == 0

    for _ in range(3):
        p1._is_local_java_import("com.example.Service")
    info_j = p1._java_source_root_prefix_cached.cache_info()
    assert info_j.hits >= 2
    assert info_j.misses == 1
