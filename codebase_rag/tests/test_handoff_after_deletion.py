"""A reused updater holds what a fresh index of the tree left holds.

The watcher, the MCP server's re-index and any caller that keeps one
`GraphUpdater` across runs drop a deleted file's state with
`remove_file_from_state`. A table it misses keeps the file for the updater's
life: the project index hand-off writes it, though a fresh index of the same
tree has none of it, and neither has the Rust engine, which reads every file
again (issue #3787). Each case deletes a file that imports another, one per
way the import processor reads a language's imports, a PHP file declaring a
class, and a C++ header beside its source, whose method the header's leftover
span records kept alive.
"""

from __future__ import annotations

import os
from collections.abc import Iterable
from pathlib import Path
from typing import NamedTuple

import pytest

from codebase_rag import constants as cs
from codebase_rag.canonical_graph import canonical
from codebase_rag.config import settings
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.tests.test_graph_updater_index_engine import LANGUAGE_FIXTURES, _write
from codebase_rag.tests.test_handoff import (
    _FRONTENDS,
    _INDEX,
    _embedded_graph,
    _lines,
    _updater,
)

L = cs.SupportedLanguage

# Each importer below names its provider in another package, so its import
# map has an entry; the shared fixtures' Go, Java, Rust, C# and Scala files
# call into their own package, which needs no import.
GO_FIXTURE = {
    "go.mod": "module example.com/shapes\n\ngo 1.22\n",
    "main.go": (
        'package main\n\nimport "example.com/shapes/geo"\n\n'
        "func main() {\n\tgeo.Area(2)\n}\n"
    ),
    "geo/shape.go": "package geo\n\nfunc Area(side int) int {\n\treturn side * side\n}\n",
}
JAVA_FIXTURE = {
    "src/demo/util/Util.java": (
        "package demo.util;\n\npublic class Util {\n"
        "    public static int helper(int x) { return x + 1; }\n}\n"
    ),
    "src/demo/Main.java": (
        "package demo;\n\nimport demo.util.Util;\n\npublic class Main {\n"
        "    public int run() { return Util.helper(2); }\n}\n"
    ),
}
RUST_FIXTURE = {
    "src/lib.rs": "mod util;\nuse util::helper;\n\npub fn run() -> i32 {\n    helper(1)\n}\n",
    "src/util.rs": "pub fn helper(x: i32) -> i32 {\n    x + 1\n}\n",
}
CSHARP_FIXTURE = {
    "Util.cs": (
        "namespace Demo.Lib {\n  public class Util {\n"
        "    public static int Helper(int x) { return x + 1; }\n  }\n}\n"
    ),
    "Program.cs": (
        "using Demo.Lib;\nnamespace Demo {\n  public class Program {\n"
        "    public static int Main() { return Util.Helper(2); }\n  }\n}\n"
    ),
}
SCALA_FIXTURE = {
    "Util.scala": (
        "package demo.lib\n\nobject Util {\n  def helper(x: Int): Int = x + 1\n}\n"
    ),
    "Main.scala": (
        "package demo\n\nimport demo.lib.Util\n\nobject Main {\n"
        "  def run(): Int = Util.helper(2)\n}\n"
    ),
}
# Nested `module`s key their bindings under their own qns
# (`demo.src.App.App`, `demo.src.App.App.Inner`), beside the file's.
JULIA_NESTED_FIXTURE = {
    "src/Util.jl": "module Util\nexport helper\nhelper(x) = x + 1\nend\n",
    "src/App.jl": (
        "module App\nusing ..Util\nmodule Inner\nusing ..Util: helper\nend\n"
        "run() = Util.helper(2)\nend\n"
    ),
}
# `src/a.jl`'s `module B; module C` and `src/a/B.jl`'s `module C` key their
# bindings under one qn, `demo.src.a.B.C`, which is neither file's module.
JULIA_SHARED_SCOPE_FIXTURE = {
    "src/Util.jl": "module Util\nexport helper\nhelper(x) = x + 1\nend\n",
    "src/a.jl": "module B\nmodule C\nusing Util: helper\nend\nend\n",
    "src/a/B.jl": "module C\nusing Util\nend\n",
}
# `src/a.jl`'s `module B` keys its bindings under `demo.src.a.B`, which is the
# file module of `src/a/B.jl` too. That map is the file's parse output, as the
# file's parse empties it in a fresh index; the nested module's bindings take
# the key only while no file module has it. `src/a.jl` as given (one with no
# function in `module B`, one with a function there, which a reused updater
# re-parses when `src/a/B.jl` goes), and as an edit rewrites it. The function's
# import stays whole-module: a selected `g` resolves its call exactly only
# through the key, and a new updater or a reingest re-resolves no call of
# `src/a.jl` when `src/a/B.jl` goes, which is not what these check.
JULIA_FILE_SCOPE_FIXTURE = {
    "src/Util.jl": "module Util\nexport helper\nhelper(x) = x + 1\nend\n",
    "src/Other.jl": "module Other\nexport g\ng(x) = x\nend\n",
    "src/a/B.jl": "using Util\nf() = helper(1)\n",
}
JULIA_FILE_SCOPE_NESTED = {
    "imports_only": (
        "module B\nusing Other\nend\n",
        "module B\nusing Other: g\nend\n",
    ),
    "with_function": (
        "module B\nusing Other\nrun() = g(1)\nend\n",
        "module B\nusing Other\nrun() = g(2)\nend\n",
    ),
}
_NESTED = pytest.mark.parametrize(
    "nested", list(JULIA_FILE_SCOPE_NESTED), ids=list(JULIA_FILE_SCOPE_NESTED)
)
JULIA_FILE_SCOPE_KEY = "demo.src.a.B"
# Added between the run that parsed a file and the one that deletes it, so
# that run's per-run resets come between, the Julia path caches' among them.
LATER_ADDITIONS = {
    "src/Extra.jl": "module Extra\nf() = 1\nend\n",
    "extra.py": "def f():\n    return 1\n",
}
# A tree, and the file deleted from it.
DELETIONS = {
    "python": (LANGUAGE_FIXTURES[L.PYTHON], "main.py"),
    "javascript": (LANGUAGE_FIXTURES[L.JS], "main.js"),
    "typescript": (LANGUAGE_FIXTURES[L.TS], "main.ts"),
    "go": (GO_FIXTURE, "main.go"),
    "java": (JAVA_FIXTURE, "src/demo/Main.java"),
    "rust": (RUST_FIXTURE, "src/lib.rs"),
    "c_sharp": (CSHARP_FIXTURE, "Program.cs"),
    "scala": (SCALA_FIXTURE, "Main.scala"),
    "cpp": (LANGUAGE_FIXTURES[L.CPP], "main.cpp"),
    "cpp_header": (LANGUAGE_FIXTURES[L.CPP], "util.hpp"),
    "php": (LANGUAGE_FIXTURES[L.PHP], "src/Main.php"),
    "php_class": (LANGUAGE_FIXTURES[L.PHP], "src/Util.php"),
    "lua": (LANGUAGE_FIXTURES[L.LUA], "main.lua"),
    "dart": (LANGUAGE_FIXTURES[L.DART], "lib/main.dart"),
    "julia": (LANGUAGE_FIXTURES[L.JULIA], "src/Main.jl"),
    "julia_nested": (JULIA_NESTED_FIXTURE, "src/App.jl"),
}
_CASES = pytest.mark.parametrize(
    ("files", "deleted"), list(DELETIONS.values()), ids=list(DELETIONS)
)


class _Indexed(NamedTuple):
    reused: GraphUpdater
    fresh: GraphUpdater
    module_qns: set[str]
    path: Path


@pytest.fixture(autouse=True)
def _frontends_need_no_compiler(monkeypatch: pytest.MonkeyPatch) -> None:
    for name, value in _FRONTENDS.items():
        monkeypatch.setattr(settings, name, value)


def _index(
    files: dict[str, str],
    deleted: str,
    tmp_path: Path,
    added_between: dict[str, str] | None = None,
) -> _Indexed:
    """One updater run over `files`, then again once `deleted` is gone, and
    one run afresh over what is left; with the module qns `deleted` held.
    With `added_between`, the reused updater runs once more before the
    deletion, over those files added."""
    repo = _write(tmp_path / "repo", files)
    path = repo / deleted
    with _embedded_graph(tmp_path / "reused.sqlite") as ingestor:
        reused = _updater(
            repo,
            ingestor,
            state_dir=tmp_path / "reused" / "state",
            handoff_dir=tmp_path / "reused" / "handoffs",
        )
        reused.run()
        module_map = reused.factory.definition_processor.module_qn_to_file_path
        module_qns = {qn for qn, owner in module_map.items() if owner == path}
        if added_between is not None:
            _write(repo, added_between)
            reused.run()
        path.unlink()
        reused.run()
    with _embedded_graph(tmp_path / "fresh.sqlite") as ingestor:
        fresh = _updater(
            repo,
            ingestor,
            state_dir=tmp_path / "fresh" / "state",
            handoff_dir=tmp_path / "fresh" / "handoffs",
        )
        fresh.run()
    assert module_qns
    return _Indexed(reused, fresh, module_qns, path)


def _attribute_names(holder) -> set[str]:
    names = set(getattr(holder, "__dict__", {}))
    for cls in type(holder).__mro__:
        slots = getattr(cls, "__slots__", ())
        names.update((slots,) if isinstance(slots, str) else slots)
    return {name for name in names if hasattr(holder, name)}


def _entries(table) -> Iterable:
    """A table's keys, and the paths it maps them to; a collection's items."""
    if isinstance(table, dict):
        return [*table, *(value for value in table.values() if isinstance(value, Path))]
    if isinstance(table, set | frozenset | list | tuple):
        return table
    return ()


def _names(entry, module_qns: set[str], path: Path) -> bool:
    """Whether `entry` names one of the modules, a definition in one, or the
    file itself."""
    match entry:
        case str():
            return any(entry == qn or entry.startswith(f"{qn}.") for qn in module_qns)
        case Path():
            return entry == path
        case tuple():
            return any(_names(part, module_qns, path) for part in entry)
        case _:
            return False


def _naming(
    updater: GraphUpdater, module_qns: set[str], path: Path
) -> dict[str, set[str]]:
    """The entries of each table of the updater and its processors that
    name the deleted file, its modules or their definitions."""
    factory = updater.factory
    holders = {
        "updater": updater,
        "factory": factory,
        "imports": factory.import_processor,
        "definitions": factory.definition_processor,
        "types": factory.type_inference,
        "calls": factory.call_processor,
    }
    found: dict[str, set[str]] = {}
    for holder_name, holder in holders.items():
        for name in _attribute_names(holder):
            entries = {
                repr(entry)
                for entry in _entries(getattr(holder, name))
                if _names(entry, module_qns, path)
            }
            if entries:
                found[f"{holder_name}.{name}"] = entries
    return found


@_CASES
def test_its_project_index_is_a_fresh_index_s(
    files: dict[str, str], deleted: str, tmp_path: Path
) -> None:
    _index(files, deleted, tmp_path)

    assert _lines(tmp_path / "reused" / "handoffs" / _INDEX) == _lines(
        tmp_path / "fresh" / "handoffs" / _INDEX
    )


@_CASES
def test_its_tables_name_the_file_as_a_fresh_index_s_do(
    files: dict[str, str], deleted: str, tmp_path: Path
) -> None:
    # Beside the index: the import sites, the span records, the PHP class
    # index and the rest the hand-off does not write, but resolution reads.
    indexed = _index(files, deleted, tmp_path)

    assert _naming(indexed.reused, indexed.module_qns, indexed.path) == _naming(
        indexed.fresh, indexed.module_qns, indexed.path
    )


def test_a_deletion_keeps_what_another_file_binds_in_a_shared_scope(
    tmp_path: Path,
) -> None:
    # `src/a.jl` takes back its own bindings under the shared scope, and
    # leaves `src/a/B.jl`'s `using Util` there: that unchanged file is never
    # parsed again to write it back (#3787 review). Its tables are not
    # compared: the surviving `demo.src.a.B` is named inside the deleted
    # `demo.src.a`, yet is live.
    _index(JULIA_SHARED_SCOPE_FIXTURE, "src/a.jl", tmp_path)

    assert _lines(tmp_path / "reused" / "handoffs" / _INDEX) == _lines(
        tmp_path / "fresh" / "handoffs" / _INDEX
    )


def test_an_edit_keeps_what_another_file_binds_in_a_shared_scope(
    tmp_path: Path,
) -> None:
    # Re-parsing `src/a.jl` drops the bindings its last parse wrote under the
    # shared scope, and only those (#3787 review).
    edited = {"src/a.jl": "module B\nmodule C\nusing Util: helper as h\nend\nend\n"}
    repo = _write(tmp_path / "repo", JULIA_SHARED_SCOPE_FIXTURE)
    with _embedded_graph(tmp_path / "reused.sqlite") as ingestor:
        reused = _updater(
            repo,
            ingestor,
            state_dir=tmp_path / "reused" / "state",
            handoff_dir=tmp_path / "reused" / "handoffs",
        )
        reused.run()
        _write(repo, edited)
        reused.run()
    with _embedded_graph(tmp_path / "fresh.sqlite") as ingestor:
        _updater(
            repo,
            ingestor,
            state_dir=tmp_path / "fresh" / "state",
            handoff_dir=tmp_path / "fresh" / "handoffs",
        ).run()

    assert _lines(tmp_path / "reused" / "handoffs" / _INDEX) == _lines(
        tmp_path / "fresh" / "handoffs" / _INDEX
    )


@pytest.mark.parametrize(
    "case", ["julia_nested", "python", "rust"], ids=["julia_nested", "python", "rust"]
)
def test_a_deletion_runs_later_leaves_what_a_fresh_index_leaves(
    case: str, tmp_path: Path
) -> None:
    # What the file's parse recorded must outlast the runs between, and the
    # per-run resets they make, to be found and dropped when it goes.
    files, deleted = DELETIONS[case]
    indexed = _index(files, deleted, tmp_path, added_between=LATER_ADDITIONS)

    assert _lines(tmp_path / "reused" / "handoffs" / _INDEX) == _lines(
        tmp_path / "fresh" / "handoffs" / _INDEX
    )
    assert _naming(indexed.reused, indexed.module_qns, indexed.path) == _naming(
        indexed.fresh, indexed.module_qns, indexed.path
    )


class _Left(NamedTuple):
    """What a run leaves: its project index (unless asked for none), its
    graph, and the import map under the shared key (unless asked for none)."""

    index: list[str] | None
    graph: list[str]
    scope: dict[str, str] | None


# A reused updater compares its index and graph. A new one compares its graph:
# its index lists only the modules it parsed until #3796's fix, and it holds
# no import maps for the files it did not parse. A reingest writes no index.
_SHAPES = ("reused", "new", "reingest")


def _left(
    updater: GraphUpdater, export: list[str], handoffs: Path, shape: str
) -> _Left:
    return _Left(
        _lines(handoffs / _INDEX) if shape == "reused" else None,
        export,
        None
        if shape == "new"
        else updater.factory.import_processor.import_mapping.get(JULIA_FILE_SCOPE_KEY),
    )


def _against_fresh(
    tmp_path: Path,
    nested: str,
    shape: str,
    edit: bool = False,
    deleted: str | None = None,
) -> tuple[_Left, _Left]:
    """`JULIA_FILE_SCOPE_FIXTURE` with the `nested` form of `src/a.jl`
    indexed, then `src/a.jl` edited and `deleted` gone, on the updater
    `shape` names; and a fresh index of what is left. With both, the edit has
    a run of its own, on the first updater."""
    given, rewritten = JULIA_FILE_SCOPE_NESTED[nested]
    repo = _write(tmp_path / "repo", {**JULIA_FILE_SCOPE_FIXTURE, "src/a.jl": given})
    edited = {"src/a.jl": rewritten} if edit else None
    state = tmp_path / "changed" / "state"
    handoffs = tmp_path / "changed" / "handoffs"
    with _embedded_graph(tmp_path / "changed.sqlite") as ingestor:
        updater = _updater(repo, ingestor, state_dir=state, handoff_dir=handoffs)
        updater.run()
        changed: list[str] = []
        if edited is not None:
            _write(repo, edited)
            # An incremental run re-hashes only a file stamped later than its
            # hash cache, here under the updater's own state directory.
            stamp = (state / cs.HASH_CACHE_FILENAME).stat().st_mtime + 1.0
            for rel in edited:
                os.utime(repo / rel, (stamp, stamp))
            changed = list(edited)
            if deleted is not None:
                updater.run()
                changed = []
        if deleted is not None:
            (repo / deleted).unlink()
        match shape:
            case "reingest":
                updater.reingest(changed, deleted=[deleted] if deleted else [])
            case "new":
                updater = _updater(
                    repo, ingestor, state_dir=state, handoff_dir=handoffs
                )
                updater.run()
            case _:
                updater.run()
        left = _left(
            updater, canonical(ingestor.export_graph_to_dict(), repo), handoffs, shape
        )
    fresh_handoffs = tmp_path / "fresh" / "handoffs"
    with _embedded_graph(tmp_path / "fresh.sqlite") as ingestor:
        fresh = _updater(
            repo,
            ingestor,
            state_dir=tmp_path / "fresh" / "state",
            handoff_dir=fresh_handoffs,
        )
        fresh.run()
        fresh_left = _left(
            fresh,
            canonical(ingestor.export_graph_to_dict(), repo),
            fresh_handoffs,
            shape,
        )
    return left, fresh_left


@_NESTED
@pytest.mark.parametrize("shape", _SHAPES)
@pytest.mark.parametrize(
    "deleted", ["src/a/B.jl", "src/a.jl"], ids=["file_module", "nested_module"]
)
def test_a_deletion_leaves_a_file_module_s_scope_as_a_fresh_index_does(
    deleted: str, shape: str, nested: str, tmp_path: Path
) -> None:
    # Deleting `src/a/B.jl` hands its key to `src/a.jl`'s `module B`, whose
    # bindings no run writes again unless it re-parses `src/a.jl`; deleting
    # `src/a.jl` leaves the file's map as its parse wrote it (#3787 review).
    left, fresh = _against_fresh(tmp_path, nested, shape, deleted=deleted)

    assert left == fresh


@_NESTED
@pytest.mark.parametrize("shape", _SHAPES)
@pytest.mark.parametrize(
    "deleted",
    [None, "src/a/B.jl", "src/a.jl"],
    ids=["nothing", "file_module", "nested_module"],
)
def test_an_edit_leaves_a_file_module_s_scope_as_a_fresh_index_does(
    deleted: str | None, shape: str, nested: str, tmp_path: Path
) -> None:
    # Re-parsing `src/a.jl` while `src/a/B.jl` holds the key must not add the
    # nested module's bindings to the file's map, nor the file's to the nested
    # module's IMPORTS edges, and its later deletion must not leave them there
    # (#3787 review).
    left, fresh = _against_fresh(tmp_path, nested, shape, edit=True, deleted=deleted)

    assert left == fresh
