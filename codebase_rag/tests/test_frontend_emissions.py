"""The builder publishes compiler facts, supplies module names and owns cleanup."""

import json
from collections import defaultdict
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag import constants as cs
from codebase_rag.config import settings
from codebase_rag.function_registry import FunctionRegistryTrie
from codebase_rag.parsers.cpp_frontend import cpp_frontend_available
from codebase_rag.parsers.emissions import EdgeFact, FrontendEmitResult, NodeFact
from codebase_rag.parsers.frontends import EMITTING_FRONTENDS, FrontendEmitContext
from codebase_rag.tests.test_graph_updater_incremental_rename import (
    InMemoryGraph,
    _make_updater,
)
from codebase_rag.types_defs import NodeType, SimpleNameLookup


@pytest.mark.skipif(not cpp_frontend_available(), reason="libclang not available")
@pytest.mark.parametrize("mode", [cs.CppFrontend.HYBRID, cs.CppFrontend.LIBCLANG])
def test_libclang_uses_supplied_names_and_defers_publication(
    tmp_path: Path, mode: cs.CppFrontend, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "CPP_FRONTEND", mode)
    (tmp_path / "limit.h").write_text("#define LIMIT 3\n")
    (tmp_path / "limit.cpp").write_text(
        '#include "limit.h"\nint bound() { return LIMIT; }\n'
    )
    (tmp_path / "compile_commands.json").write_text(
        json.dumps(
            [
                {
                    "directory": str(tmp_path),
                    "arguments": ["c++", "-std=c++17", "limit.cpp"],
                    "file": "limit.cpp",
                }
            ]
        )
    )
    sink = MagicMock()
    names: SimpleNameLookup = defaultdict(set)
    registry = FunctionRegistryTrie(names)
    # Deliberately different from a local walk. The compiler cannot pick its
    # own collision winner and still connect the use to this header.
    ctx = FrontendEmitContext(
        ingestor=sink,
        repo_path=tmp_path,
        project_name="proj",
        compdb_dir=tmp_path,
        function_registry=registry,
        simple_name_lookup=names,
        module_names={"limit.cpp": "proj.impl", "limit.h": "proj.header"},
    )
    result = EMITTING_FRONTENDS[cs.SupportedLanguage.CPP].emit(ctx)
    assert not sink.mock_calls
    assert not registry.keys()
    assert not names
    macro = "proj.header.LIMIT"
    assert any(
        isinstance(f, NodeFact) and f.properties.get("qualified_name") == macro
        for f in result.facts
    )
    if mode == cs.CppFrontend.HYBRID:
        assert not result.covered_files
        assert result.pending_macro_calls
        assert any(
            isinstance(f, EdgeFact)
            and f.kind == "IMPORTS"
            and f.source[2] == "proj.impl"
            and f.target[2] == "proj.header"
            for f in result.facts
        )
    else:
        assert "limit.cpp" in result.covered_files
    result.publish(sink, registry, names)
    assert sink.ensure_node_batch.called
    assert names["LIMIT"] == {macro}
    assert registry[macro] == NodeType.FUNCTION
    assert registry.sources(macro) == {"limit.h"}


def _function(qualified_name: str, source: str) -> NodeFact:
    return NodeFact(
        "Function",
        {
            "qualified_name": qualified_name,
            "name": qualified_name.rsplit(".", maxsplit=1)[-1],
            "path": source,
        },
        cs.SupportedLanguage.CPP,
    )


def test_watch_retracts_only_the_touched_registration(tmp_path: Path) -> None:
    path = tmp_path / "item.h"
    path.write_text("int x();\n")
    graph = InMemoryGraph()
    updater = _make_updater(tmp_path, graph)
    registry = updater.function_registry
    module = f"{updater.project_name}.item"
    own, foreign = f"{module}.owned", f"{module}.nested.keep"
    result = FrontendEmitResult(
        facts=[_function(own, "item.h"), _function(foreign, "item/nested.h")]
    )
    result.publish(graph, registry, updater.simple_name_lookup)
    updater.remove_file_from_state(path, frontend_current=True)
    assert own in registry
    assert foreign in registry
    updater.remove_file_from_state(path)
    assert own not in registry
    assert not registry.sources(own)
    assert foreign in registry
    assert registry.sources(foreign) == {"item/nested.h"}
    assert own not in updater.simple_name_lookup.get("owned", set())


def test_a_shared_definition_lasts_only_until_both_owners_leave(tmp_path: Path) -> None:
    graph = InMemoryGraph()
    updater = _make_updater(tmp_path, graph)
    registry = updater.function_registry
    name = f"{updater.project_name}.item.inner.shared"
    for path in ("item.h", "item/inner.h"):
        source = tmp_path / path
        source.parent.mkdir(exist_ok=True)
        source.write_text("int shared();\n")
        FrontendEmitResult(facts=[_function(name, path)]).publish(graph, registry)
    updater.remove_file_from_state(tmp_path / "item.h")
    assert name in registry
    assert registry.sources(name) == {"item/inner.h"}
    updater.remove_file_from_state(tmp_path / "item/inner.h")
    assert name not in registry


def test_out_of_line_definition_is_owned_by_the_file_that_registered_it(
    tmp_path: Path,
) -> None:
    graph = InMemoryGraph()
    updater = _make_updater(tmp_path, graph)
    registry = updater.function_registry
    name = f"{updater.project_name}.header.Shape.area"
    path = tmp_path / "impl.cpp"
    path.write_text("int Shape::area() { return 0; }\n")
    FrontendEmitResult(facts=[_function(name, path.name)]).publish(graph, registry)
    updater.remove_file_from_state(path)
    assert name not in registry
