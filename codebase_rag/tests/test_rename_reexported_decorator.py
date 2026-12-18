"""A re-exported decorator in a nested body is still a rename site."""

from __future__ import annotations

import asyncio
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag.graph_dialects import DIALECT_SQLITE, get_dialect
from codebase_rag.mcp.tools import MCPToolsRegistry
from codebase_rag.services.graph_service import MemgraphIngestor

CALLS = """import fixture_pkg as pkg

def make():
    @pkg.decorate
    def inner():
        return 17
    return inner()

def shadowed(pkg):
    @pkg.decorate
    def inner():
        return 11
    return inner()
"""


@pytest.mark.parametrize("ambiguous", [False, True], ids=["exact", "two_source_roots"])
def test_rename_follows_a_reexported_decorator_into_nested_definitions(
    tmp_path: Path,
    ambiguous: bool,
) -> None:
    root = tmp_path / "project"
    package = root / "fixture_pkg"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("from .util import decorate as decorate\n")
    (package / "util.py").write_text("def decorate(fn):\n    return fn\n")
    source = root / "use.py"
    source.write_text(CALLS)
    if ambiguous:
        rival = root / "other" / "fixture_pkg"
        rival.mkdir(parents=True)
        (rival / "__init__.py").write_text("decorate = lambda fn: fn\n")

    async def run() -> object:
        with MemgraphIngestor(
            "localhost",
            7687,
            dialect=get_dialect(DIALECT_SQLITE),
            sqlite_path=str(tmp_path / "graph.sqlite"),
        ) as ingestor:
            registry = MCPToolsRegistry(
                project_root=str(root), ingestor=ingestor, cypher_gen=MagicMock()
            )
            assert "Successfully indexed" in await registry.index_repository()
            names = await registry.resolve("decorate")
            assert isinstance(names, list), names
            assert len(names) == 1, names
            return await registry.rename(names[0]["qualified_name"], "wrap")

    result = asyncio.run(run())
    assert isinstance(result, dict), result
    if ambiguous:
        assert result["unplanned"], result
        assert not result.get("applied"), result
        assert source.read_text() == CALLS
        assert (package / "util.py").read_text() == "def decorate(fn):\n    return fn\n"
        return
    assert result.get("applied"), result
    assert result["verdict"]["ok"], result
    assert source.read_text() == CALLS.replace("@pkg.decorate", "@pkg.wrap", 1)
    assert (package / "__init__.py").read_text() == "from .util import wrap as wrap\n"


def test_preserve_the_export_alias_when_renaming_a_single_letter() -> None:
    from codebase_rag.editing.imports import ANY_MODULE, SymbolMove, _py_rewrite

    rename = SymbolMove("a", ANY_MODULE, ANY_MODULE, new_name="apply", rebind=True)
    assert (
        _py_rewrite("from .base import a  as a", rename)
        == "from .base import apply  as apply"
    )


def test_preserve_the_export_alias_for_combining_mark_identifier() -> None:
    from codebase_rag.editing.imports import ANY_MODULE, SymbolMove, _py_rewrite

    name = "q\u0301"
    rename = SymbolMove(name, ANY_MODULE, ANY_MODULE, new_name="wrap", rebind=True)
    assert (
        _py_rewrite(f"from .base import {name}  as {name}", rename)
        == "from .base import wrap  as wrap"
    )


def _run_mcp_rename(root: Path, db_path: Path, old_name: str, new_name: str) -> dict:
    async def run() -> object:
        with MemgraphIngestor(
            "localhost",
            7687,
            dialect=get_dialect(DIALECT_SQLITE),
            sqlite_path=str(db_path),
        ) as ingestor:
            registry = MCPToolsRegistry(
                project_root=str(root), ingestor=ingestor, cypher_gen=MagicMock()
            )
            assert "Successfully indexed" in await registry.index_repository()
            names = await registry.resolve(old_name)
            assert isinstance(names, list), names
            assert len(names) == 1, names
            return await registry.rename(names[0]["qualified_name"], new_name)

    result = asyncio.run(run())
    assert isinstance(result, dict), result
    return result


def test_rename_refuses_when_package_init_overrides_reexport_via_match_capture(
    tmp_path: Path,
) -> None:
    root = tmp_path / "project"
    package = root / "fixture_pkg"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text(
        "from .util import decorate as decorate\n"
        "def replacement(fn):\n"
        "    return fn\n"
        "match replacement:\n"
        "    case _ as decorate:\n"
        "        pass\n"
    )
    (package / "util.py").write_text("def decorate(fn):\n    return fn\n")
    source = root / "use.py"
    source.write_text(CALLS)

    result = _run_mcp_rename(root, tmp_path / "graph.sqlite", "decorate", "wrap")
    assert result["unplanned"], result
    assert not result.get("applied"), result
    assert source.read_text() == CALLS


def test_class_local_qualifier_shadows_class_decorator_only(
    tmp_path: Path,
) -> None:
    root = tmp_path / "project"
    package = root / "fixture_pkg"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("from .util import decorate as decorate\n")
    (package / "util.py").write_text("def decorate(fn):\n    return fn\n")
    use_code = (
        "import fixture_pkg as pkg\n\n"
        "def make():\n"
        "    class Box:\n"
        "        pkg = object()\n\n"
        "        @pkg.decorate\n"
        "        def shadowed_method(self):\n"
        "            return 1\n\n"
        "        def real_method(self):\n"
        "            @pkg.decorate\n"
        "            def inner():\n"
        "                return 2\n"
        "            return inner()\n"
        "    return Box\n"
    )
    source = root / "use.py"
    source.write_text(use_code)

    result = _run_mcp_rename(root, tmp_path / "graph.sqlite", "decorate", "wrap")
    assert result.get("applied"), result
    assert result["verdict"]["ok"], result
    updated = source.read_text()
    assert "        @pkg.decorate\n        def shadowed_method" in updated
    assert "            @pkg.wrap\n            def inner():" in updated


def test_conditional_class_local_qualifier_refuses_decorator_rename(
    tmp_path: Path,
) -> None:
    root = tmp_path / "project"
    package = root / "fixture_pkg"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("from .util import decorate as decorate\n")
    (package / "util.py").write_text("def decorate(fn):\n    return fn\n")
    use_code = (
        "import fixture_pkg as pkg\n\n"
        "flag = False\n\n"
        "def make():\n"
        "    class Box:\n"
        "        if flag:\n"
        "            pkg = object()\n\n"
        "        @pkg.decorate\n"
        "        def maybe_method(self):\n"
        "            return 1\n"
        "    return Box\n"
    )
    source = root / "use.py"
    source.write_text(use_code)

    result = _run_mcp_rename(root, tmp_path / "graph.sqlite", "decorate", "wrap")
    assert result["unplanned"], result
    assert not result.get("applied"), result
    assert source.read_text() == use_code


def test_intermediate_suffix_competing_package_refuses_reexported_decorator(
    tmp_path: Path,
) -> None:
    root = tmp_path / "project"
    package = root / "src" / "pkg"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("from .util import decorate as decorate\n")
    (package / "util.py").write_text("def decorate(fn):\n    return fn\n")
    rival = root / "other" / "src" / "pkg"
    rival.mkdir(parents=True)
    (rival / "__init__.py").write_text("decorate = lambda fn: fn\n")
    use_code = (
        "import src.pkg as pkg\n\n"
        "def make():\n"
        "    @pkg.decorate\n"
        "    def inner():\n"
        "        return 1\n"
        "    return inner()\n"
    )
    source = root / "use.py"
    source.write_text(use_code)

    result = _run_mcp_rename(root, tmp_path / "graph.sqlite", "decorate", "wrap")
    assert result["unplanned"], result
    assert not result.get("applied"), result
    assert source.read_text() == use_code


def test_staging_refuses_when_decorator_proof_input_changes_after_planning(
    tmp_path: Path,
) -> None:
    from codebase_rag.editing.rename import Renamer, RenameRefused

    root = tmp_path / "project"
    package = root / "fixture_pkg"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("from .util import decorate as decorate\n")
    (package / "util.py").write_text("def decorate(fn):\n    return fn\n")
    source = root / "use.py"
    source.write_text(CALLS)

    with MemgraphIngestor(
        "localhost",
        7687,
        dialect=get_dialect(DIALECT_SQLITE),
        sqlite_path=str(tmp_path / "graph.sqlite"),
    ) as ingestor:
        registry = MCPToolsRegistry(
            project_root=str(root), ingestor=ingestor, cypher_gen=MagicMock()
        )
        assert "Successfully indexed" in asyncio.run(registry.index_repository())
        names = asyncio.run(registry.resolve("decorate"))
        assert isinstance(names, list), names
        qn = names[0]["qualified_name"]
        project = qn.split(".")[0]
        planner = Renamer(root, ingestor.fetch_all, project)
        report = planner.plan(qn, "wrap")
        source.write_text(
            CALLS.replace("import fixture_pkg as pkg", "import other_pkg as pkg", 1)
        )
        with pytest.raises(RenameRefused):
            planner._stage(report, "wrap")


def test_comprehension_walrus_rebinding_refuses_reexported_decorator(
    tmp_path: Path,
) -> None:
    root = tmp_path / "project"
    package = root / "fixture_pkg"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("from .util import decorate as decorate\n")
    (package / "util.py").write_text("def decorate(fn):\n    return fn\n")
    use_code = (
        "import fixture_pkg as pkg\n"
        "replacement = object()\n"
        "[(pkg := replacement) for _ in range(1)]\n\n"
        "def make():\n"
        "    @pkg.decorate\n"
        "    def inner():\n"
        "        return 1\n"
        "    return inner()\n"
    )
    source = root / "use.py"
    source.write_text(use_code)

    result = _run_mcp_rename(root, tmp_path / "graph.sqlite", "decorate", "wrap")
    assert result["unplanned"], result
    assert not result.get("applied"), result
    assert source.read_text() == use_code


def test_class_global_reassignment_refuses_method_nested_decorator(
    tmp_path: Path,
) -> None:
    root = tmp_path / "project"
    package = root / "fixture_pkg"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("from .util import decorate as decorate\n")
    (package / "util.py").write_text("def decorate(fn):\n    return fn\n")
    use_code = (
        "import fixture_pkg as pkg\n"
        "replacement = object()\n\n"
        "def make():\n"
        "    class Box:\n"
        "        global pkg\n"
        "        pkg = replacement\n\n"
        "        def real_method(self):\n"
        "            @pkg.decorate\n"
        "            def inner():\n"
        "                return 2\n"
        "            return inner()\n"
        "    return Box\n"
    )
    source = root / "use.py"
    source.write_text(use_code)

    result = _run_mcp_rename(root, tmp_path / "graph.sqlite", "decorate", "wrap")
    assert result["unplanned"], result
    assert not result.get("applied"), result
    assert source.read_text() == use_code


def test_nfkc_equivalent_local_binding_shadows_decorator_qualifier(
    tmp_path: Path,
) -> None:
    root = tmp_path / "project"
    package = root / "fixture_pkg"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("from .util import decorate as decorate\n")
    (package / "util.py").write_text("def decorate(fn):\n    return fn\n")
    use_code = (
        "import fixture_pkg as pkg\n\n"
        "def make():\n"
        "    \U0001d429\U0001d424\U0001d420 = object()\n"
        "    @pkg.decorate\n"
        "    def inner():\n"
        "        return 1\n"
        "    return inner()\n"
    )
    source = root / "use.py"
    source.write_text(use_code, encoding="utf-8")

    result = _run_mcp_rename(root, tmp_path / "graph.sqlite", "decorate", "wrap")
    assert result.get("applied"), result
    assert "@pkg.decorate" in source.read_text(encoding="utf-8")


def test_latin1_package_init_still_proves_reexported_decorator(
    tmp_path: Path,
) -> None:
    root = tmp_path / "project"
    package = root / "fixture_pkg"
    package.mkdir(parents=True)
    (package / "__init__.py").write_bytes(
        "# -*- coding: latin-1 -*-\n"
        "# caf\xe9\n"
        "from .util import decorate as decorate\n".encode("latin-1")
    )
    (package / "util.py").write_text("def decorate(fn):\n    return fn\n")
    source = root / "use.py"
    source.write_text(CALLS)

    result = _run_mcp_rename(root, tmp_path / "graph.sqlite", "decorate", "wrap")
    assert result.get("applied"), result
    assert result["verdict"]["ok"], result
    assert source.read_text() == CALLS.replace("@pkg.decorate", "@pkg.wrap", 1)
