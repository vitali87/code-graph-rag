"""A sync names a Go definition as a fresh index does beside another file's
definition holding its name.

`Core.cs` declares `namespace Util { class Helper }`, which is
`proj.Core.Util.Helper`: the qualified name `Core/Util.go`'s `func Helper`
derives too. A fresh index registers the C# class first (its file is walked
first), so the Go function takes its `@line` variant. A sync registered the
definitions of the files it re-parses before it read the other files' back
from the graph, so the re-parsed Go function found the name free and came
out plain. A holder added, deleted or edited re-parsed no Go file at all,
so the Go function kept the name it had. Either way the graph depended on
which files the sync happened to re-parse.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from codebase_rag import constants as cs
from codebase_rag.checkout_state import state_file
from codebase_rag.function_registry import FunctionRegistryTrie
from codebase_rag.name_partners import NamePartners
from codebase_rag.parser_loader import load_parsers
from codebase_rag.tests.test_incremental_interface_skip import (
    _diff,
    _materialise,
    _snapshot,
    _updater,
)
from codebase_rag.types_defs import PropertyDict, ResultRow
from evals.cgr_graph import _StatefulIngestor

CS_HOLDER = "namespace Util {\n    public class Helper {}\n}\n"
CS_ELSEWHERE = "namespace Other {\n    public class Helper {}\n}\n"
PY_HOLDER = "class Util:\n    def Helper(self):\n        return 1\n"
GO_UTIL = "package util\n\nfunc Helper() {}\n\nfunc Use() {\n\tHelper()\n}\n"
GO_UTIL_MOVED = (
    "package util\n\n// moved\nfunc Helper() {}\n\nfunc Use() {\n\tHelper()\n}\n"
)
GO_UTIL_WITHOUT_HELPER = "package util\n\nfunc Use() {}\n"
GO_OTHER = "package util\n\nfunc Other() {\n\tHelper()\n}\n"
GO_PACKAGE = {"Core/Util.go": GO_UTIL, "Core/x.go": GO_OTHER}

# `Core/Util.go` attaches `M` to its type `T`: `proj.Core.Util.T.M`, which
# names `func M` of `Core/Util/T.go` too. Receiver methods register after
# every function, so the method holds the `@line` variant while `M` exists.
GO_RECEIVER = "package util\n\ntype T struct{}\n\nfunc (T) M() {}\n"
GO_SUBPACKAGE = "package t\n\nfunc M() {}\n"
GO_SUBPACKAGE_WITHOUT_M = "package t\n\nfunc N() {}\n"
GO_RECEIVER_MOVED = "package util\n\ntype T struct{}\n\n// moved\nfunc (T) M() {}\n"

# A holder of Go's name that also collides with a file in its own language:
# `Other.X` is `proj.Core.Other.X`, as is `def X` of `Core/Other.py`.
PY_TWO_HOLDER = (
    "class Util:\n    def Helper(self):\n        return 1\n\n\n"
    "class Other:\n    def X(self):\n        return 2\n"
)
PY_OTHER = "def X():\n    return 3\n"
PY_OTHER_WITHOUT_X = "def Y():\n    return 3\n"
# `Other.X` alone: walked after `Core/Other.py` as `Core/__init__.py`, before
# it as `Core.py`.
PY_OTHER_HOLDER = "class Other:\n    def X(self):\n        return 2\n"
CS_OTHER = "namespace Other {\n    public class X {}\n}\n"

# A cascade: dropping Go's `Helper` gives `Core/__init__.py`'s nested class
# the plain `proj.Core.Util.Helper`, and with it its method, line 3, the name
# `proj.Core.Util.Helper.M` an unchanged file below holds.
PY_NESTED_HOLDER = (
    "class Util:\n    class Helper:\n        def M(self):\n            return 1\n"
)
PY_HELPER_M = "def M():\n    return 1\n"
# One level deeper: the file below holds `M` as a class whose method `Z`
# another file holds too; once the class gives up the name, `Z` frees up.
PY_HELPER_CLASS_M = "class M:\n    def Z(self):\n        return 1\n"
PY_Z = "def Z():\n    return 1\n"

# The receiver type in one file, its method in another: `(T).M` of
# `Core/methods.go` is `proj.Core.Util.T.M`, under the module of the file
# declaring `T`, not its own, and so is `func M` of `Core/Util/T.go`.
GO_TYPE_ONLY = "package util\n\ntype T struct{}\n"
GO_METHOD_ONLY = "package util\n\nfunc (T) M() {}\n"


def _split_receiver(methods_file: str, sub: str) -> dict[str, str]:
    return {
        "Core/Util.go": GO_TYPE_ONLY,
        methods_file: GO_METHOD_ONLY,
        "Core/Util/T.go": sub,
    }


_Edits = dict[str, str | None]

SCENARIOS: list[tuple[str, dict[str, str], _Edits, cs.NodeLabel, str]] = [
    (
        "go-edited-beside-cs",
        {"Core.cs": CS_HOLDER, **GO_PACKAGE},
        {"Core/Util.go": GO_UTIL_MOVED},
        cs.NodeLabel.FUNCTION,
        "proj.Core.Util.Helper@4",
    ),
    (
        "cs-deleted",
        {"Core.cs": CS_HOLDER, **GO_PACKAGE},
        {"Core.cs": None},
        cs.NodeLabel.FUNCTION,
        "proj.Core.Util.Helper",
    ),
    (
        "cs-added",
        GO_PACKAGE,
        {"Core.cs": CS_HOLDER},
        cs.NodeLabel.FUNCTION,
        "proj.Core.Util.Helper@3",
    ),
    (
        "cs-namespace-renamed",
        {"Core.cs": CS_HOLDER, **GO_PACKAGE},
        {"Core.cs": CS_ELSEWHERE},
        cs.NodeLabel.FUNCTION,
        "proj.Core.Util.Helper",
    ),
    (
        "go-edited-beside-python",
        {"Core.py": PY_HOLDER, **GO_PACKAGE},
        {"Core/Util.go": GO_UTIL_MOVED},
        cs.NodeLabel.FUNCTION,
        "proj.Core.Util.Helper@4",
    ),
    (
        # `Core/__init__.py` is walked after `Core/Util.go`, so the Go
        # function keeps the name and the Python method takes `@line`, until
        # the function goes.
        "go-loses-name-to-later-python",
        {"Core/__init__.py": PY_HOLDER, **GO_PACKAGE},
        {"Core/Util.go": GO_UTIL_WITHOUT_HELPER},
        cs.NodeLabel.METHOD,
        "proj.Core.Util.Helper",
    ),
    (
        "go-takes-name-from-later-python",
        {
            "Core/__init__.py": PY_HOLDER,
            "Core/Util.go": GO_UTIL_WITHOUT_HELPER,
            "Core/x.go": GO_OTHER,
        },
        {"Core/Util.go": GO_UTIL},
        cs.NodeLabel.FUNCTION,
        "proj.Core.Util.Helper",
    ),
    (
        "go-subpackage-frees-receiver-method",
        {"Core/Util.go": GO_RECEIVER, "Core/Util/T.go": GO_SUBPACKAGE},
        {"Core/Util/T.go": GO_SUBPACKAGE_WITHOUT_M},
        cs.NodeLabel.METHOD,
        "proj.Core.Util.T.M",
    ),
    (
        # `Core/Other.py` is walked before `Core/__init__.py`, so the method
        # holds `X@7`; re-parsing the holder for Go's sake must keep it.
        "holder-keeps-its-other-collision",
        {"Core/__init__.py": PY_TWO_HOLDER, "Core/Other.py": PY_OTHER, **GO_PACKAGE},
        {"Core/Util.go": GO_UTIL_MOVED},
        cs.NodeLabel.METHOD,
        "proj.Core.Other.X@7",
    ),
    (
        # The mirror: `Core.py` is walked first and keeps `Other.X` plain.
        "earlier-holder-keeps-its-other-name",
        {"Core.py": PY_TWO_HOLDER, "Core/Other.py": PY_OTHER, **GO_PACKAGE},
        {"Core/Util.go": GO_UTIL_MOVED},
        cs.NodeLabel.METHOD,
        "proj.Core.Other.X",
    ),
    (
        # The unchanged function sits in a file below the re-parsed one, and
        # a receiver method registers after every function.
        "go-receiver-method-edited-beside-subpackage",
        {"Core/Util.go": GO_RECEIVER, "Core/Util/T.go": GO_SUBPACKAGE},
        {"Core/Util.go": GO_RECEIVER_MOVED},
        cs.NodeLabel.METHOD,
        "proj.Core.Util.T.M@6",
    ),
    # A receiver method declared beside its type's file, not in it. Both
    # walk orders: `Core/A.go` before the type's file, `Core/methods.go`
    # after it.
    (
        "subpackage-renames-function-beside-split-method",
        _split_receiver("Core/methods.go", GO_SUBPACKAGE),
        {"Core/Util/T.go": GO_SUBPACKAGE_WITHOUT_M},
        cs.NodeLabel.METHOD,
        "proj.Core.Util.T.M",
    ),
    (
        "subpackage-renames-function-beside-split-method-walked-first",
        _split_receiver("Core/A.go", GO_SUBPACKAGE),
        {"Core/Util/T.go": GO_SUBPACKAGE_WITHOUT_M},
        cs.NodeLabel.METHOD,
        "proj.Core.Util.T.M",
    ),
    (
        "subpackage-adds-function-beside-split-method",
        _split_receiver("Core/methods.go", GO_SUBPACKAGE_WITHOUT_M),
        {"Core/Util/T.go": GO_SUBPACKAGE},
        cs.NodeLabel.METHOD,
        "proj.Core.Util.T.M@3",
    ),
    (
        "subpackage-adds-function-beside-split-method-walked-first",
        _split_receiver("Core/A.go", GO_SUBPACKAGE_WITHOUT_M),
        {"Core/Util/T.go": GO_SUBPACKAGE},
        cs.NodeLabel.METHOD,
        "proj.Core.Util.T.M@3",
    ),
    (
        "subpackage-deleted-beside-split-method",
        _split_receiver("Core/methods.go", GO_SUBPACKAGE),
        {"Core/Util/T.go": None},
        cs.NodeLabel.METHOD,
        "proj.Core.Util.T.M",
    ),
    # A name a changed file adds where an unchanged file already holds it,
    # outside any Go module. Walked after the holder, the new function takes
    # `X@1`; walked before it, the plain name, and the holder's method `X@2`.
    (
        "python-adds-name-a-later-file-holds",
        {"Core/__init__.py": PY_OTHER_HOLDER, "Core/Other.py": PY_OTHER_WITHOUT_X},
        {"Core/Other.py": PY_OTHER},
        cs.NodeLabel.FUNCTION,
        "proj.Core.Other.X",
    ),
    (
        "python-adds-name-an-earlier-file-holds",
        {"Core.py": PY_OTHER_HOLDER, "Core/Other.py": PY_OTHER_WITHOUT_X},
        {"Core/Other.py": PY_OTHER},
        cs.NodeLabel.FUNCTION,
        "proj.Core.Other.X@1",
    ),
    (
        # `Core.cs` is walked before `Core/Other.py`, whose `def X` it now
        # names too; with no `Core/__init__.py` the C# module stays bare.
        "csharp-added-with-name-a-later-file-holds",
        {"Core/Other.py": PY_OTHER},
        {"Core.cs": CS_OTHER},
        cs.NodeLabel.CLASS,
        "proj.Core.Other.X",
    ),
    (
        "partner-takes-name-a-file-below-holds",
        {
            "Core/__init__.py": PY_NESTED_HOLDER,
            "Core/Util/Helper.py": PY_HELPER_M,
            **GO_PACKAGE,
        },
        {"Core/Util.go": GO_UTIL_WITHOUT_HELPER},
        cs.NodeLabel.METHOD,
        "proj.Core.Util.Helper.M",
    ),
    (
        "partner-takes-name-whose-holder-frees-another",
        {
            "Core/__init__.py": PY_NESTED_HOLDER,
            "Core/Util/Helper.py": PY_HELPER_CLASS_M,
            "Core/Util/Helper/M.py": PY_Z,
            **GO_PACKAGE,
        },
        {"Core/Util.go": GO_UTIL_WITHOUT_HELPER},
        cs.NodeLabel.FUNCTION,
        "proj.Core.Util.Helper.M.Z",
    ),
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


def _apply_after_cache(root: Path, edits: _Edits) -> None:
    # Dated past the hash cache, as a later save is, so a coarse-timestamp
    # filesystem cannot hide the change.
    cache_mtime = state_file(root, cs.HASH_CACHE_FILENAME).stat().st_mtime
    for rel, text in edits.items():
        path = root / rel
        if text is None:
            path.unlink()
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
            os.utime(path, (cache_mtime + 1, cache_mtime + 1))
        os.utime(path.parent, (cache_mtime + 1, cache_mtime + 1))


def _clean(root: Path) -> tuple[frozenset, frozenset]:
    store = _StatefulIngestor()
    _updater(store, root).run(force=True)
    return _snapshot(store)


@pytest.mark.usefixtures("_needs_go_csharp_python")
def test_a_sync_names_go_definitions_as_a_fresh_index_does(tmp_path: Path) -> None:
    for idx, (name, files, edits, label, expected_qn) in enumerate(SCENARIOS):
        modes = (False, True) if idx < 3 else (True,)
        for reuse in modes:
            root = tmp_path / f"{name}_{reuse}" / "proj"
            _materialise(root, files)
            store = _StatefulIngestor()
            updater = _updater(store, root)
            updater.run(force=True)
            _apply_after_cache(root, edits)
            (updater if reuse else _updater(store, root)).run(force=False)
            synced = _snapshot(store)
            names = {
                uid for (node_label, uid) in store.nodes if node_label == label.value
            }
            assert expected_qn in names, (name, reuse, sorted(names))
            clean = _clean(root)
            assert synced == clean, (name, reuse, _diff(synced, clean))


@pytest.mark.usefixtures("_needs_go_csharp_python")
@pytest.mark.parametrize("reuse", [False, True], ids=["new-updater", "reused"])
@pytest.mark.parametrize(
    ("files", "edits", "label", "expected_qn"),
    [scenario[1:] for scenario in SCENARIOS],
    ids=[scenario[0] for scenario in SCENARIOS],
)
def test_a_reingest_names_go_definitions_as_a_fresh_index_does(
    temp_repo: Path,
    files: dict[str, str],
    edits: _Edits,
    label: cs.NodeLabel,
    expected_qn: str,
    reuse: bool,
) -> None:
    """The watcher's path: `reingest` of the edited files pairs them with
    the files whose names move with them, as a sync does (#3947)."""
    root = temp_repo / "proj"
    _materialise(root, files)
    store = _StatefulIngestor()
    updater = _updater(store, root)
    updater.run(force=True)

    _apply_after_cache(root, edits)
    changed = [root / rel for rel, text in edits.items() if text is not None]
    gone = [root / rel for rel, text in edits.items() if text is None]
    (updater if reuse else _updater(store, root)).reingest(changed, deleted=gone)

    reingested = _snapshot(store)
    names = {uid for (node_label, uid) in store.nodes if node_label == label.value}
    assert expected_qn in names, sorted(map(str, names))
    clean = _clean(root)
    assert reingested == clean, _diff(reingested, clean)


@pytest.mark.usefixtures("_needs_go_csharp_python")
def test_a_failed_read_of_the_held_names_leaves_the_old_subtrees(
    temp_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The stale-subtree deletes run only once every pre-parse read has
    # succeeded; the held names are one, so their failure must not leave the
    # changed files' definitions and the edges into them deleted.
    root = temp_repo / "proj"
    _materialise(root, {"Core.cs": CS_HOLDER, **GO_PACKAGE})
    store = _StatefulIngestor()
    _updater(store, root).run(force=True)
    nodes = set(store.nodes)
    edges = store.keyed_edges
    _apply_after_cache(root, {"Core/Util.go": GO_UTIL_MOVED})

    read = store.fetch_all

    def failing(query: str, params: PropertyDict | None = None) -> list[ResultRow]:
        if query == cs.CYPHER_PROJECT_DEFINITION_QNS:
            raise RuntimeError("graph read failed")
        return read(query, params)

    monkeypatch.setattr(store, "fetch_all", failing)
    updater = _updater(store, root)
    with pytest.raises(RuntimeError, match="graph read failed"):
        updater.run(force=False)

    assert nodes - set(store.nodes) == set()
    assert edges - store.keyed_edges == set()


_WALKED = (
    "Core.cs",
    "Core/methods.go",
    "Core/Util.go",
    "Core/x.go",
    "Core/Util/T.go",
    "Other.cs",
    "README.md",
)


def _row(path: str, qn: str) -> ResultRow:
    return {cs.KEY_PATH: path, cs.KEY_QUALIFIED_NAME: f"proj.{qn}"}


_STORED = [
    _row("Core.cs", "Core.Util.Helper"),
    _row("Core/Util.go", "Core.Util.Helper@3"),
    _row("Core/Util.go", "Core.Util.T"),
    _row("Core/methods.go", "Core.Util.T.M@3"),
    _row("Core/Util/T.go", "Core.Util.T.M"),
    _row("Core/x.go", "Core.x.Other"),
    _row("Other.cs", "Other.Util.Helper"),
]


def _partners(*touched: str) -> NamePartners:
    return NamePartners("proj", _WALKED, _STORED, frozenset(touched))


def test_a_file_sharing_a_stored_name_with_a_changed_file_is_its_partner() -> None:
    # Whatever the language, and whichever holds the plain name: the name
    # comes back to the other once the changed file's goes.
    partners = _partners("Core/Util/T.go")
    assert partners.partners({"Core/Util/T.go"}, {"Core/Util/T.go"}) == {
        "Core/methods.go"
    }
    assert partners.entangled == {"Core/Util/T.go", "Core/methods.go"}
    assert _partners().partners({"Core/Util.go"}, {"Core/Util.go"}) == {"Core.cs"}
    # A file the run re-parses already is no partner to look for.
    assert _partners().partners({"Core/Util.go"}, {"Core/Util.go", "Core.cs"}) == set()
    quiet = {"Core/x.go", "README.md"}
    assert _partners().partners(quiet, quiet) == set()


def test_only_a_file_with_another_files_name_under_its_module_is_probed() -> None:
    touched = ("Core/Util/T.go", "Core/x.go", "Other.cs", "Core.cs")
    partners = _partners(*touched)
    assert partners.to_probe(touched, set(touched)) == ["Core/Util/T.go", "Core.cs"]
    # Once every file holding a name under its module re-parses too, a
    # file has none left to take.
    assert partners.to_probe(["Core/Util/T.go"], {*touched, "Core/methods.go"}) == []


def test_a_held_name_a_probed_file_takes_brings_in_its_holder() -> None:
    partners = _partners("Core/Util/T.go")
    held = partners.held({"Core/Util/T.go"})
    assert "proj.Core.Util.T.M@3" in held
    assert "proj.Core.Util.T.M" not in held
    assert partners.holders(
        {"proj.Core.Util.T.M"}, {"Core/Util/T.go"}, {"Core/Util/T.go"}
    ) == {"Core/methods.go"}
    assert partners.entangled == {"Core/Util/T.go", "Core/methods.go"}


def test_files_the_run_reparses_that_share_a_stored_name_are_paired() -> None:
    # Neither file is touched, as a waiter is not: the pair is found among
    # the files re-parsed, whatever brought them in.
    partners = _partners()
    assert partners.among(["Core.cs", "Core/Util.go", "Core/x.go"]) == {
        "Core.cs",
        "Core/Util.go",
    }
    # One side alone re-parses with the other's name held, not cleared.
    assert partners.among(["Core.cs", "Core/methods.go"]) == set()
    assert partners.entangled == set()


def test_a_name_an_unparsed_file_holds_takes_the_line_variant() -> None:
    registry = FunctionRegistryTrie()
    registry.hold_unparsed(frozenset({"proj.Core.Util.Helper"}))
    assert registry.register_unique_qn("proj.Core.Util.Helper", 4) == (
        "proj.Core.Util.Helper@4"
    )
    assert registry.variants("proj.Core.Util.Helper") == [
        "proj.Core.Util.Helper",
        "proj.Core.Util.Helper@4",
    ]
    assert registry.held_taken() == {"proj.Core.Util.Helper"}
    # Lifted once the graph is read back: the holder is an entry by then.
    registry.hold_unparsed(frozenset())
    assert registry.register_unique_qn("proj.Core.Util.Use", 6) == (
        "proj.Core.Util.Use"
    )
