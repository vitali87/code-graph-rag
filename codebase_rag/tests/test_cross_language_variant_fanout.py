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

import json
import os
from collections.abc import Callable
from pathlib import Path

import pytest

from codebase_rag import constants as cs
from codebase_rag import index_engine
from codebase_rag.checkout_state import state_file
from codebase_rag.function_registry import FunctionRegistryTrie
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.index_engine import parse_index_engine
from codebase_rag.parser_loader import load_parsers
from codebase_rag.tests.test_incremental_interface_skip import (
    PROJECT,
    _diff,
    _materialise,
    _snapshot,
    _updater,
)
from codebase_rag.types_defs import NodeType
from codebase_rag.utils.qn_markers import natural_qn, strip_all_markers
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

_COMMENT = {
    ".go": "// edited\n",
    ".py": "# edited\n",
    ".cs": "// edited\n",
    ".rs": "// edited\n",
}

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

GO_TYPE = "package util\n\ntype T struct{}\n\nfunc Use(t T) {\n\tt.M()\n}\n"
PY_REDEFINED = (
    "class Util:\n    def Helper(self):\n        return 1\n\n"
    "    def Helper(self):\n        return 2\n"
)


def _go_build(tag: str) -> str:
    return f"//go:build {tag}\n\npackage util\n\nfunc (T) M() {{}}\n"


PY_NESTED_CLASS = (
    "class Util:\n    class Helper:\n        def __init__(self):\n"
    "            self.x = 1\n"
)
PY_NESTED_CLASS_TWICE = PY_NESTED_CLASS + (
    "\n    class Helper:\n        def __init__(self):\n            self.x = 2\n"
)
PY_CONSTRUCTOR = "from Core import Util\n\n\ndef run():\n    return Util.Helper()\n"
GO_HELPER = "package util\n\nfunc Helper() {}\n"
GO_HELPER_TAKING_FUNC = "package util\n\nfunc Helper(f func()) {\n\tf()\n}\n"
PY_HELPER_TAKING_FUNC = (
    "class Util:\n    @staticmethod\n    def Helper(fn):\n        return fn()\n"
)
PY_PASSES_CALLBACK = (
    "from Core import Util\n\n\ndef cb():\n    return 1\n\n\n"
    "def run():\n    return Util.Helper(cb)\n"
)

RS_BLOCK_ITEM = (
    "fn helper() {}\n\npub fn other() {\n    helper();\n}\n\n"
    "pub fn run() {\n    fn helper() {}\n    helper();\n}\n"
)

# Same-named definitions of the caller's language beside a holder of
# another's: the call binds them as it does with no holder, the whole fan-out
# kept (PR #3956 review). (files, the holder, the caller, its CALLS edges)
BESIDE_A_HOLDER: dict[str, tuple[dict[str, str], str, str, int]] = {
    # Go's receiver methods register after every file's pass, so Python's
    # `def M` of `Core/Util/T.py` holds `proj.Core.Util.T.M`, and each
    # build's `M` takes a variant of it.
    "two-go-builds-beside-python": (
        {
            "Core/Util/T.py": "def M():\n    return 1\n",
            "Core/Util.go": GO_TYPE,
            "Core/t_linux.go": _go_build("linux"),
            "Core/t_windows.go": _go_build("windows"),
        },
        "Core/Util/T.py",
        "proj.Core.Util.Use",
        2,
    ),
    # `Core/Util.go` is walked first and holds `proj.Core.Util.Helper`, so
    # both Python definitions take variants of it.
    "two-python-definitions-beside-go": (
        {
            "Core/Util.go": GO_HELPER,
            "Core/__init__.py": PY_REDEFINED,
            "app.py": PY_CALLER,
        },
        "Core/Util.go",
        "proj.app.run",
        2,
    ),
    # A class constructs with the `__init__` under its own `Helper@2`, not
    # under the natural name Go's function holds (PR #3956 review).
    "python-class-beside-go": (
        {
            "Core/Util.go": GO_HELPER,
            "Core/__init__.py": PY_NESTED_CLASS,
            "app.py": PY_CONSTRUCTOR,
        },
        "Core/Util.go",
        "proj.app.run",
        1,
    ),
    # Each of two same-named classes runs its own `__init__`, as two Java
    # classes run their constructors (issue #2007).
    "two-python-classes-beside-go": (
        {
            "Core/Util.go": GO_HELPER,
            "Core/__init__.py": PY_NESTED_CLASS_TWICE,
            "app.py": PY_CONSTRUCTOR,
        },
        "Core/Util.go",
        "proj.app.run",
        2,
    ),
    # The callback a Python call passes binds Python's own parameter, which
    # Python's method invokes, not the parameter of Go's function holding
    # its natural name.
    "python-callable-parameter-beside-go": (
        {
            "Core/Util.go": GO_HELPER_TAKING_FUNC,
            "Core/__init__.py": PY_HELPER_TAKING_FUNC,
            "app.py": PY_PASSES_CALLBACK,
        },
        "Core/Util.go",
        HELPER,
        1,
    ),
    # `src.py` is walked before `src/lib.rs` and holds `proj.src.lib.helper`.
    # A call outside `run` binds the module's `helper`, not the one `run`'s
    # block declares, which shares its natural name (issue #1061), nor the
    # Python method.
    "rust-block-item-beside-python": (
        {
            "src.py": "class lib:\n    def helper(self):\n        return 1\n",
            "src/lib.rs": RS_BLOCK_ITEM,
        },
        "src.py",
        "proj.src.lib.other",
        1,
    ),
}
HOLDER_SYNCS = [
    (name, edited)
    for name, (files, _holder, _caller, _calls) in BESIDE_A_HOLDER.items()
    for edited in sorted(files)
]


@pytest.fixture
def _needs_parsers() -> None:
    parsers, _ = load_parsers()
    for language in (
        cs.SupportedLanguage.GO,
        cs.SupportedLanguage.CSHARP,
        cs.SupportedLanguage.PYTHON,
        cs.SupportedLanguage.RUST,
    ):
        if language not in parsers:
            pytest.skip(f"{language.value} parser not available")


def _edges_into_helper(store: _StatefulIngestor, natural: str = HELPER) -> set[Edge]:
    return {
        (str(source), rel, target_label, str(target), resolution)
        for edge in store.keyed_edges
        for (_sl, source, rel, target_label, target, _site) in [edge]
        if rel in (cs.RelationshipType.CALLS, cs.RelationshipType.INSTANTIATES)
        and natural_qn(str(target)) == natural
        for resolution in [str(store.props_for(edge).get(cs.KEY_RESOLUTION))]
    }


def _edges_from(store: _StatefulIngestor, caller: str) -> list[tuple[str, ...]]:
    # Each end without its markers: with no holder, one of the caller's
    # definitions keeps the plain name another language holds beside it, and
    # a member of a class variant (`Helper@2.__init__`) is named under it.
    return sorted(
        (rel, target_label, strip_all_markers(str(target)), resolution)
        for edge in store.keyed_edges
        for (_sl, source, rel, target_label, target, _site) in [edge]
        if strip_all_markers(str(source)) == caller
        and rel in (cs.RelationshipType.CALLS, cs.RelationshipType.INSTANTIATES)
        for resolution in [str(store.props_for(edge).get(cs.KEY_RESOLUTION))]
    )


type Make = Callable[[_StatefulIngestor, Path], GraphUpdater]


def _index(root: Path, make: Make = _updater) -> _StatefulIngestor:
    store = _StatefulIngestor()
    make(store, root).run(force=True)
    return store


def _sync_after_editing(
    store: _StatefulIngestor,
    root: Path,
    files: dict[str, str],
    edited: str,
    make: Make = _updater,
) -> None:
    # Appended, so no definition moves and every name stays as it was; dated
    # past the hash cache, as a later save is.
    path = root / edited
    path.write_text(files[edited] + _COMMENT[path.suffix], encoding="utf-8")
    cache_mtime = state_file(root, cs.HASH_CACHE_FILENAME).stat().st_mtime
    for touched in (path, path.parent):
        os.utime(touched, (cache_mtime + 1, cache_mtime + 1))
    make(store, root).run(force=False)


@pytest.mark.usefixtures("_needs_parsers")
@pytest.mark.parametrize("name", sorted(SCENARIOS))
def test_a_call_fans_out_only_over_its_own_languages_variants(
    temp_repo: Path, name: str
) -> None:
    files, expected = SCENARIOS[name]
    root = temp_repo / "proj"
    _materialise(root, files)

    assert _edges_into_helper(_index(root)) == expected


@pytest.mark.usefixtures("_needs_parsers")
@pytest.mark.parametrize(("name", "edited"), SYNCS)
def test_a_sync_fans_out_as_a_fresh_index_does(
    temp_repo: Path, name: str, edited: str
) -> None:
    files, expected = SCENARIOS[name]
    root = temp_repo / "proj"
    _materialise(root, files)
    store = _index(root)

    _sync_after_editing(store, root, files, edited)

    assert _edges_into_helper(store) == expected
    synced, clean = _snapshot(store), _snapshot(_index(root))
    assert synced == clean, _diff(synced, clean)


def _without_holder(temp_repo: Path, name: str) -> list[tuple[str, ...]]:
    files, holder, caller, _calls = BESIDE_A_HOLDER[name]
    root = temp_repo / "alone" / "proj"
    _materialise(root, {rel: text for rel, text in files.items() if rel != holder})
    return _edges_from(_index(root), caller)


@pytest.mark.usefixtures("_needs_parsers")
@pytest.mark.parametrize("name", sorted(BESIDE_A_HOLDER))
def test_a_holder_in_another_language_keeps_the_callers_whole_fan_out(
    temp_repo: Path, name: str
) -> None:
    files, _holder, caller, calls = BESIDE_A_HOLDER[name]
    root = temp_repo / "proj"
    _materialise(root, files)

    found = _edges_from(_index(root), caller)

    assert found == _without_holder(temp_repo, name)
    assert [edge[0] for edge in found].count(cs.RelationshipType.CALLS) == calls


@pytest.mark.usefixtures("_needs_parsers")
@pytest.mark.parametrize(("name", "edited"), HOLDER_SYNCS)
def test_a_sync_beside_a_holder_fans_out_as_a_fresh_index_does(
    temp_repo: Path, name: str, edited: str
) -> None:
    files, _holder, caller, _calls = BESIDE_A_HOLDER[name]
    root = temp_repo / "proj"
    _materialise(root, files)
    store = _index(root)

    _sync_after_editing(store, root, files, edited)

    assert _edges_from(store, caller) == _without_holder(temp_repo, name)
    synced, clean = _snapshot(store), _snapshot(_index(root))
    assert synced == clean, _diff(synced, clean)


# Go's index, link and calls on the Rust engine, which the Go preview puts
# there (docs/reports/PHASE3_GO.md, section 10): its call pass fans a Go call
# out over Go's own variants, and step 8 runs a sync there too, re-reading
# every Go file, so its sync must answer as its fresh index and Python do.
@pytest.fixture
def _go_on_the_engine(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(index_engine, "PREVIEW", frozenset({cs.SupportedLanguage.GO}))


def _engine_updater(store: _StatefulIngestor, root: Path) -> GraphUpdater:
    parsers, queries = load_parsers()
    updater = GraphUpdater(
        ingestor=store,
        repo_path=root,
        parsers=parsers,
        queries=queries,
        project_name=PROJECT,
        index_engine=parse_index_engine(f"{cs.SupportedLanguage.GO}=rust"),
    )
    assert cs.SupportedLanguage.GO in updater.rust_languages
    return updater


@pytest.mark.usefixtures("_needs_parsers", "_go_on_the_engine")
@pytest.mark.parametrize(("name", "edited"), SYNCS)
def test_a_sync_on_the_engine_fans_out_as_a_fresh_index_does(
    temp_repo: Path, name: str, edited: str
) -> None:
    files, expected = SCENARIOS[name]
    root = temp_repo / "proj"
    _materialise(root, files)
    store = _index(root, _engine_updater)
    assert _edges_into_helper(store) == expected

    _sync_after_editing(store, root, files, edited, _engine_updater)

    assert _edges_into_helper(store) == expected
    synced, clean = _snapshot(store), _snapshot(_index(root, _engine_updater))
    assert synced == clean, _diff(synced, clean)
    pythons = _snapshot(_index(root))
    assert synced == pythons, _diff(synced, pythons)


@pytest.mark.usefixtures("_needs_parsers", "_go_on_the_engine")
@pytest.mark.parametrize(
    ("name", "edited"),
    [
        (name, edited)
        for name, edited in HOLDER_SYNCS
        if any(rel.endswith(cs.EXT_GO) for rel in BESIDE_A_HOLDER[name][0])
    ],
)
def test_a_sync_on_the_engine_beside_a_holder_fans_out_as_a_fresh_index_does(
    temp_repo: Path, name: str, edited: str
) -> None:
    files, _holder, caller, _calls = BESIDE_A_HOLDER[name]
    root = temp_repo / "proj"
    _materialise(root, files)
    store = _index(root, _engine_updater)

    _sync_after_editing(store, root, files, edited, _engine_updater)

    assert _edges_from(store, caller) == _without_holder(temp_repo, name)
    synced, clean = _snapshot(store), _snapshot(_index(root, _engine_updater))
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


def _notebook(source: str) -> str:
    return json.dumps(
        {
            "cells": [
                {
                    "cell_type": "code",
                    "execution_count": None,
                    "metadata": {},
                    "outputs": [],
                    "source": source.splitlines(keepends=True),
                }
            ],
            "metadata": {
                "kernelspec": {"language": "python", "name": "python3"},
                "language_info": {"name": "python"},
            },
            "nbformat": 4,
            "nbformat_minor": 5,
        }
    )


# A notebook keeps its extension in its module's name, `proj.Core.ipynb`,
# which `Core/ipynb/Util.go` extends; the notebook is walked first, so its
# method holds the plain name and Go's function takes `@3`. Its cells are
# Python's, though no grammar reads `.ipynb` (PR #3956 review).
NOTEBOOK_HELPER = "proj.Core.ipynb.Util.Helper"
NOTEBOOK_BESIDE_GO = {
    "Core.ipynb": _notebook(PY_HOLDER),
    "Core/ipynb/Util.go": GO_UTIL,
    "Core/ipynb/x.go": GO_OTHER,
}


@pytest.mark.usefixtures("_needs_parsers")
@pytest.mark.parametrize("edited", ["Core/ipynb/Util.go", "Core/ipynb/x.go"])
def test_a_sync_reads_a_notebooks_definitions_back_as_python(
    temp_repo: Path, edited: str
) -> None:
    root = temp_repo / "proj"
    _materialise(root, NOTEBOOK_BESIDE_GO)
    expected = {
        (caller, cs.RelationshipType.CALLS, cs.NodeLabel.FUNCTION, target, "exact")
        for caller in ("proj.Core.ipynb.Util.Use", "proj.Core.ipynb.x.Other")
        for target in [f"{NOTEBOOK_HELPER}@3"]
    }
    store = _index(root)
    assert _edges_into_helper(store, NOTEBOOK_HELPER) == expected

    # A new updater reads the notebook's method back from the graph.
    _sync_after_editing(store, root, NOTEBOOK_BESIDE_GO, edited)

    assert _edges_into_helper(store, NOTEBOOK_HELPER) == expected
    synced, clean = _snapshot(store), _snapshot(_index(root))
    assert synced == clean, _diff(synced, clean)
