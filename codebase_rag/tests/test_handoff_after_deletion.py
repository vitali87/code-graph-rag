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
# function in `module B`, one with a function there), and as an edit rewrites
# it. Selective imports in `module B` are covered separately below (#3837).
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
# `src/a.jl`'s `module B; module C` and `src/a/B.jl`'s `module C` both bind
# `Shared` under `demo.src.a.B.C`, which `src/a/B/C.jl`, when there, owns. A
# fresh index parses `src/a/B.jl` after `src/a.jl`, so its `Stats` binding is
# the one the key keeps while no file module owns it.
JULIA_SAME_NAME_FIXTURE = {
    "src/Util.jl": "module Util\nexport Shared\nShared(x) = x\nend\n",
    "src/Stats.jl": "module Stats\nexport Shared\nShared(x) = 2x\nend\n",
    "src/a.jl": "module B\nmodule C\nusing Util: Shared\nend\nend\n",
    "src/a/B.jl": "module C\nusing Stats: Shared\nend\n",
}
JULIA_SAME_NAME_OWNER = {"src/a/B/C.jl": "f() = 1\n"}
JULIA_SAME_NAME_KEY = "demo.src.a.B.C"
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


def test_project_index_and_tables_match_fresh_after_deletion(tmp_path: Path) -> None:
    for case, (files, deleted) in DELETIONS.items():
        sub = tmp_path / case
        indexed = _index(files, deleted, sub)
        assert _lines(sub / "reused" / "handoffs" / _INDEX) == _lines(
            sub / "fresh" / "handoffs" / _INDEX
        ), case
        assert _naming(indexed.reused, indexed.module_qns, indexed.path) == _naming(
            indexed.fresh, indexed.module_qns, indexed.path
        ), case


def test_deletion_and_edit_keep_another_files_bindings_in_shared_scope(
    tmp_path: Path,
) -> None:
    sub_del = tmp_path / "del"
    _index(JULIA_SHARED_SCOPE_FIXTURE, "src/a.jl", sub_del)
    assert _lines(sub_del / "reused" / "handoffs" / _INDEX) == _lines(
        sub_del / "fresh" / "handoffs" / _INDEX
    )

    sub_ed = tmp_path / "edit"
    edited = {"src/a.jl": "module B\nmodule C\nusing Util: helper as h\nend\nend\n"}
    repo = _write(sub_ed / "repo", JULIA_SHARED_SCOPE_FIXTURE)
    with _embedded_graph(sub_ed / "reused.sqlite") as ingestor:
        reused = _updater(
            repo,
            ingestor,
            state_dir=sub_ed / "reused" / "state",
            handoff_dir=sub_ed / "reused" / "handoffs",
        )
        reused.run()
        _write(repo, edited)
        reused.run()
    with _embedded_graph(sub_ed / "fresh.sqlite") as ingestor:
        _updater(
            repo,
            ingestor,
            state_dir=sub_ed / "fresh" / "state",
            handoff_dir=sub_ed / "fresh" / "handoffs",
        ).run()
    assert _lines(sub_ed / "reused" / "handoffs" / _INDEX) == _lines(
        sub_ed / "fresh" / "handoffs" / _INDEX
    )


def test_a_deletion_runs_later_leaves_what_a_fresh_index_leaves(
    tmp_path: Path,
) -> None:
    for case in ("julia_nested", "python", "rust"):
        sub = tmp_path / case
        files, deleted = DELETIONS[case]
        indexed = _index(files, deleted, sub, added_between=LATER_ADDITIONS)
        assert _lines(sub / "reused" / "handoffs" / _INDEX) == _lines(
            sub / "fresh" / "handoffs" / _INDEX
        ), case
        assert _naming(indexed.reused, indexed.module_qns, indexed.path) == _naming(
            indexed.fresh, indexed.module_qns, indexed.path
        ), case


class _Left(NamedTuple):
    index: list[str] | None
    graph: list[str]
    scope: dict[str, str] | None


_SHAPES = ("reused", "new", "reingest")


class _Step(NamedTuple):
    rel: str
    text: str | None


def _left(
    updater: GraphUpdater, export: list[str], handoffs: Path, shape: str, key: str
) -> _Left:
    return _Left(
        None if shape == "reingest" else _lines(handoffs / _INDEX),
        export,
        None
        if shape == "new"
        else updater.factory.import_processor.import_mapping.get(key),
    )


def _against_fresh(
    tmp_path: Path, files: dict[str, str], key: str, steps: list[_Step], shape: str
) -> tuple[_Left, _Left]:
    repo = _write(tmp_path / "repo", files)
    state = tmp_path / "changed" / "state"
    handoffs = tmp_path / "changed" / "handoffs"
    with _embedded_graph(tmp_path / "changed.sqlite") as ingestor:
        updater = _updater(repo, ingestor, state_dir=state, handoff_dir=handoffs)
        updater.run()
        for number, step in enumerate(steps, start=1):
            path = repo / step.rel
            if step.text is None:
                path.unlink()
            else:
                path.write_text(step.text, encoding="utf-8")
                stamp = (state / cs.HASH_CACHE_FILENAME).stat().st_mtime + 1.0
                os.utime(path, (stamp, stamp))
            if number < len(steps) or shape == "reused":
                updater.run()
            elif shape == "new":
                updater = _updater(
                    repo, ingestor, state_dir=state, handoff_dir=handoffs
                )
                updater.run()
            elif step.text is None:
                updater.reingest([], deleted=[step.rel])
            else:
                updater.reingest([step.rel])
        left = _left(
            updater,
            canonical(ingestor.export_graph_to_dict(), repo),
            handoffs,
            shape,
            key,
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
            key,
        )
    return left, fresh_left


def _file_scope_tree(nested: str) -> dict[str, str]:
    return {**JULIA_FILE_SCOPE_FIXTURE, "src/a.jl": JULIA_FILE_SCOPE_NESTED[nested][0]}


def test_file_module_deletion_and_edit_scopes_match_fresh(tmp_path: Path) -> None:
    nested_keys = list(JULIA_FILE_SCOPE_NESTED)
    for idx, (nested, deleted, shape) in enumerate(
        (
            (nested_keys[0], "src/a/B.jl", "reused"),
            (nested_keys[0], "src/a.jl", "new"),
            (nested_keys[-1], "src/a/B.jl", "reingest"),
        )
    ):
        left, fresh = _against_fresh(
            tmp_path / f"del_{idx}",
            _file_scope_tree(nested),
            JULIA_FILE_SCOPE_KEY,
            [_Step(deleted, None)],
            shape,
        )
        assert left == fresh, (nested, deleted, shape)

    for idx, (nested, deleted, shape) in enumerate(
        (
            (nested_keys[0], None, "reused"),
            (nested_keys[0], "src/a/B.jl", "reingest"),
            (nested_keys[-1], "src/a.jl", "new"),
        )
    ):
        edit = _Step("src/a.jl", JULIA_FILE_SCOPE_NESTED[nested][1])
        left, fresh = _against_fresh(
            tmp_path / f"ed_{idx}",
            _file_scope_tree(nested),
            JULIA_FILE_SCOPE_KEY,
            [edit] if deleted is None else [edit, _Step(deleted, None)],
            shape,
        )
        assert left == fresh, (nested, deleted, shape)


def test_two_writers_of_one_name_leave_what_a_fresh_index_does(tmp_path: Path) -> None:
    for idx, (owner, order, shape) in enumerate(
        (
            (False, ("src/a.jl", "src/a/B.jl"), "reused"),
            (False, ("src/a/B.jl", "src/a.jl"), "reingest"),
            (True, ("src/a.jl", "src/a/B.jl"), "new"),
            (True, ("src/a/B.jl", "src/a.jl"), "reingest"),
        )
    ):
        files = {**JULIA_SAME_NAME_FIXTURE, **(JULIA_SAME_NAME_OWNER if owner else {})}
        steps = [_Step(rel, f"{files[rel]}# edited\n") for rel in order]
        if owner:
            steps.extend(_Step(rel, None) for rel in JULIA_SAME_NAME_OWNER)
        left, fresh = _against_fresh(
            tmp_path / f"tw_{idx}", files, JULIA_SAME_NAME_KEY, steps, shape
        )
        assert left == fresh, (owner, order, shape)
        assert shape == "new" or fresh.scope == {"Shared": "demo.src.Stats"}


def test_deleting_julia_file_modules_reresolves_nested_module_calls(
    tmp_path: Path,
) -> None:
    files = {
        **JULIA_FILE_SCOPE_FIXTURE,
        "src/a.jl": "module B\nusing Other: g\nrun() = g(1)\nend\n",
    }
    for shape in _SHAPES:
        left, fresh = _against_fresh(
            tmp_path / f"flat_{shape}",
            files,
            JULIA_FILE_SCOPE_KEY,
            [_Step("src/a/B.jl", None)],
            shape,
        )
        assert left == fresh, shape
        assert any(
            "CALLS" in line
            and "demo.src.a.B.run" in line
            and '"resolution":"exact"' in line
            for line in left.graph
        )

    deep_files = {
        "src/Other.jl": "module Other\nexport g\ng(x) = x\nend\n",
        "src/a.jl": "module B\nmodule C\nusing Other: g\nrun() = g(1)\nend\nend\n",
        "src/a/B/C.jl": "f() = 1\n",
    }
    left_d, fresh_d = _against_fresh(
        tmp_path / "deep",
        deep_files,
        JULIA_SAME_NAME_KEY,
        [_Step("src/a/B/C.jl", None)],
        "reingest",
    )
    assert left_d == fresh_d
    assert any(
        "CALLS" in line
        and "demo.src.a.B.C.run" in line
        and '"resolution":"exact"' in line
        for line in left_d.graph
    )


def test_fresh_updater_reingest_after_julia_file_deletion_reresolves_nested_module(
    tmp_path: Path,
) -> None:
    files = {
        **JULIA_FILE_SCOPE_FIXTURE,
        "src/a.jl": "module B\nusing Other: g\nrun() = g(1)\nend\n",
    }
    repo = _write(tmp_path / "repo", files)
    state = tmp_path / "changed" / "state"
    with _embedded_graph(tmp_path / "changed.sqlite") as ingestor:
        _updater(repo, ingestor, state_dir=state, handoff_dir=None).run()
        (repo / "src/a/B.jl").unlink()
        fresh_reingest = _updater(repo, ingestor, state_dir=state, handoff_dir=None)
        fresh_reingest.reingest([], deleted=["src/a/B.jl"])
        got = canonical(ingestor.export_graph_to_dict(), repo)
    with _embedded_graph(tmp_path / "fresh.sqlite") as ingestor:
        _updater(
            repo, ingestor, state_dir=tmp_path / "fresh" / "state", handoff_dir=None
        ).run()
        expected = canonical(ingestor.export_graph_to_dict(), repo)

    assert got == expected
    assert any(
        "CALLS" in line
        and "demo.src.a.B.run" in line
        and '"resolution":"exact"' in line
        for line in got
    )


def test_julia_deleted_module_ancestor_skips_symlink_replacement(
    tmp_path: Path,
) -> None:
    files = {
        **JULIA_FILE_SCOPE_FIXTURE,
        "src/a.jl": "module B\nusing Other: g\nrun() = g(1)\nend\n",
    }
    repo = _write(tmp_path / "repo", files)
    outside = tmp_path / "secret.jl"
    outside.write_text("module B\nsecret_leak() = 42\nend\n", encoding="utf-8")
    state = tmp_path / "changed" / "state"
    with _embedded_graph(tmp_path / "changed.sqlite") as ingestor:
        reused = _updater(repo, ingestor, state_dir=state, handoff_dir=None)
        reused.run()
        ancestor = repo / "src/a.jl"
        ancestor.unlink()
        try:
            ancestor.symlink_to(outside)
        except OSError:
            pytest.skip("symlinks unavailable on this platform")
        (repo / "src/a/B.jl").unlink()
        reused.reingest([], deleted=["src/a/B.jl"])
        got = canonical(ingestor.export_graph_to_dict(), repo)

    assert not any("secret_leak" in line for line in got)
