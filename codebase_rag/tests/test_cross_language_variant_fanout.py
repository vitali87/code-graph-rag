"""A call fans out only over its own language's same-named definitions (#3954).

A Python method `Util.Helper` of `Core/__init__.py` and Go's `func Helper` of
`Core/Util.go` derive one qualified name, `proj.Core.Util.Helper`, and the file
walked second takes the `@line` variant. The registry kept one variant list
per natural name across every language, and the call pass fans a callee out
over that list and marks each edge `overload`: a Go `Helper()` reached the
Python method as well, and a Python `Util().Helper()` the Go function.
Variants are duplicates within one language family (build variants,
overloads, redefinitions); another language's namesake is another entity.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from codebase_rag import constants as cs
from codebase_rag.checkout_state import state_file
from codebase_rag.function_registry import FunctionRegistryTrie
from codebase_rag.parser_loader import load_parsers
from codebase_rag.tests.test_incremental_interface_skip import (
    _diff,
    _materialise,
    _snapshot,
    _updater,
)
from codebase_rag.types_defs import NodeType
from codebase_rag.utils.qn_markers import natural_qn
from evals.cgr_graph import _StatefulIngestor

HELPER = "proj.Core.Util.Helper"

PY_HOLDER = "class Util:\n    def Helper(self):\n        return 1\n"
PY_CALLER = "from Core import Util\n\n\ndef run():\n    return Util().Helper()\n"
CS_HOLDER = "namespace Util {\n    public class Helper {}\n}\n"
CS_CALLER = (
    "namespace Util {\n    public class App {\n        public void Run() {\n"
    "            var h = new Helper();\n        }\n    }\n}\n"
)
GO_UTIL = "package util\n\nfunc Helper() {}\n\nfunc Use() {\n\tHelper()\n}\n"
GO_OTHER = "package util\n\nfunc Other() {\n\tHelper()\n}\n"
GO_PACKAGE = {"Core/Util.go": GO_UTIL, "Core/x.go": GO_OTHER}

_COMMENT = {".go": "// edited\n", ".py": "# edited\n", ".cs": "// edited\n"}

Edge = tuple[str, str, str, str, str]


def _go_calls(target: str) -> set[Edge]:
    return {
        (caller, cs.RelationshipType.CALLS, cs.NodeLabel.FUNCTION, target, "exact")
        for caller in ("proj.Core.Util.Use", "proj.Core.x.Other")
    }


# (files, the edges into `Helper`'s natural name a fresh index must hold)
SCENARIOS: dict[str, tuple[dict[str, str], set[Edge]]] = {
    # The issue: `Core/__init__.py` is walked after `Core/Util.go`, so Go
    # keeps the plain name and the Python method takes `@2`.
    "go-caller": ({"Core/__init__.py": PY_HOLDER, **GO_PACKAGE}, _go_calls(HELPER)),
    # The mirror: Python's call binds its own method only.
    "python-caller": (
        {"Core/__init__.py": PY_HOLDER, "app.py": PY_CALLER, **GO_PACKAGE},
        _go_calls(HELPER)
        | {
            (
                "proj.app.run",
                cs.RelationshipType.CALLS,
                cs.NodeLabel.METHOD,
                f"{HELPER}@2",
                "exact",
            )
        },
    ),
    # `Core.py` is walked first: the Python method holds the plain name, and
    # Go's calls of it mean Go's own `@3`.
    "go-caller-of-variant": (
        {"Core.py": PY_HOLDER, "app.py": PY_CALLER, **GO_PACKAGE},
        _go_calls(f"{HELPER}@3")
        | {
            (
                "proj.app.run",
                cs.RelationshipType.CALLS,
                cs.NodeLabel.METHOD,
                HELPER,
                "exact",
            )
        },
    ),
    # A C# class of `namespace Util` in `Core.cs` holds the plain name: a Go
    # call constructs no C# class, and `new Helper()` calls no Go function.
    "csharp-class-beside-go": (
        {"Core.cs": CS_HOLDER, "App.cs": CS_CALLER, **GO_PACKAGE},
        _go_calls(f"{HELPER}@3")
        | {
            (
                "proj.App.Util.App.Run",
                cs.RelationshipType.INSTANTIATES,
                cs.NodeLabel.CLASS,
                HELPER,
                "exact",
            )
        },
    ),
}

# Each file of each scenario edited alone, so a sync re-parses it and reads
# every other definition back from the graph.
SYNCS = [
    (name, edited)
    for name, (files, _edges) in SCENARIOS.items()
    for edited in sorted(files)
]


@pytest.fixture
def _needs_go_csharp_python() -> None:
    parsers, _ = load_parsers()
    for language in (
        cs.SupportedLanguage.GO,
        cs.SupportedLanguage.CSHARP,
        cs.SupportedLanguage.PYTHON,
    ):
        if language not in parsers:
            pytest.skip(f"{language.value} parser not available")


def _edges_into_helper(store: _StatefulIngestor) -> set[Edge]:
    return {
        (str(source), rel, target_label, str(target), resolution)
        for edge in store.keyed_edges
        for (_sl, source, rel, target_label, target, _site) in [edge]
        if rel in (cs.RelationshipType.CALLS, cs.RelationshipType.INSTANTIATES)
        and natural_qn(str(target)) == HELPER
        for resolution in [str(store.props_for(edge).get(cs.KEY_RESOLUTION))]
    }


def _index(root: Path) -> _StatefulIngestor:
    store = _StatefulIngestor()
    _updater(store, root).run(force=True)
    return store


@pytest.mark.usefixtures("_needs_go_csharp_python")
@pytest.mark.parametrize("name", sorted(SCENARIOS))
def test_a_call_fans_out_only_over_its_own_languages_variants(
    temp_repo: Path, name: str
) -> None:
    files, expected = SCENARIOS[name]
    root = temp_repo / "proj"
    _materialise(root, files)

    assert _edges_into_helper(_index(root)) == expected


@pytest.mark.usefixtures("_needs_go_csharp_python")
@pytest.mark.parametrize(("name", "edited"), SYNCS)
def test_a_sync_fans_out_as_a_fresh_index_does(
    temp_repo: Path, name: str, edited: str
) -> None:
    files, expected = SCENARIOS[name]
    root = temp_repo / "proj"
    _materialise(root, files)
    store = _index(root)

    # Appended, so no definition moves and every name stays as it was; dated
    # past the hash cache, as a later save is.
    path = root / edited
    path.write_text(files[edited] + _COMMENT[path.suffix], encoding="utf-8")
    cache_mtime = state_file(root, cs.HASH_CACHE_FILENAME).stat().st_mtime
    for touched in (path, path.parent):
        os.utime(touched, (cache_mtime + 1, cache_mtime + 1))
    _updater(store, root).run(force=False)

    assert _edges_into_helper(store) == expected
    synced, clean = _snapshot(store), _snapshot(_index(root))
    assert synced == clean, _diff(synced, clean)


def _registry() -> FunctionRegistryTrie:
    # `proj.m.f`, Go's, then two Python redefinitions and a TypeScript one,
    # each the `@line` variant of the name the first holds.
    registry = FunctionRegistryTrie()
    for language, line in (
        (cs.SupportedLanguage.GO, 1),
        (cs.SupportedLanguage.PYTHON, 2),
        (cs.SupportedLanguage.PYTHON, 3),
        (cs.SupportedLanguage.TS, 4),
    ):
        with registry.in_language(language):
            qn = registry.register_unique_qn("proj.m.f", line)
            registry[qn] = NodeType.FUNCTION
    return registry


def test_variants_answer_the_resolving_languages_family() -> None:
    registry = _registry()

    with registry.in_language(cs.SupportedLanguage.GO):
        assert registry.variants("proj.m.f") == ["proj.m.f"]
    with registry.in_language(cs.SupportedLanguage.PYTHON):
        assert registry.variants("proj.m.f") == ["proj.m.f@2", "proj.m.f@3"]
    # JavaScript calls TypeScript's definitions: one family.
    with registry.in_language(cs.SupportedLanguage.JS):
        assert registry.variants("proj.m.f") == ["proj.m.f@4"]
    # Outside a file's pass every language's variant is answered.
    assert registry.variants("proj.m.f") == [
        "proj.m.f",
        "proj.m.f@2",
        "proj.m.f@3",
        "proj.m.f@4",
    ]


def test_a_bucket_with_nothing_in_the_family_is_answered_whole() -> None:
    registry = _registry()
    # A variant of no recorded language belongs to every family, as one read
    # back from a graph row without a path does.
    registry["proj.m.f@9"] = NodeType.FUNCTION
    registry.restore_variant("proj.m.f@9")

    with registry.in_language(cs.SupportedLanguage.RUST):
        assert registry.variants("proj.m.f") == ["proj.m.f@9"]
    del registry["proj.m.f@9"]
    with registry.in_language(cs.SupportedLanguage.RUST):
        assert registry.variants("proj.m.f") == [
            "proj.m.f",
            "proj.m.f@2",
            "proj.m.f@3",
            "proj.m.f@4",
        ]


def test_a_definition_read_back_keeps_its_language() -> None:
    registry = _registry()
    registry["proj.m.f@7"] = NodeType.METHOD
    registry.mark_language("proj.m.f@7", cs.SupportedLanguage.GO)
    registry.restore_variant("proj.m.f@7")

    with registry.in_language(cs.SupportedLanguage.GO):
        assert registry.variants("proj.m.f") == ["proj.m.f", "proj.m.f@7"]
