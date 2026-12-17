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
            sqlite_path=tmp_path / "graph.sqlite",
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
