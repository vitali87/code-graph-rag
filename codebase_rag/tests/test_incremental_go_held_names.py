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
from codebase_rag.go_name_holders import GoNameHolders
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
@pytest.mark.parametrize("reuse", [False, True], ids=["new-updater", "reused"])
@pytest.mark.parametrize(
    ("files", "edits", "label", "expected_qn"),
    [scenario[1:] for scenario in SCENARIOS],
    ids=[scenario[0] for scenario in SCENARIOS],
)
def test_a_sync_names_go_definitions_as_a_fresh_index_does(
    temp_repo: Path,
    files: dict[str, str],
    edits: _Edits,
    label: cs.NodeLabel,
    expected_qn: str,
    reuse: bool,
) -> None:
    root = temp_repo / "proj"
    _materialise(root, files)
    store = _StatefulIngestor()
    updater = _updater(store, root)
    updater.run(force=True)

    _apply_after_cache(root, edits)
    (updater if reuse else _updater(store, root)).run(force=False)

    synced = _snapshot(store)
    names = {uid for (node_label, uid) in store.nodes if node_label == label.value}
    assert expected_qn in names, sorted(names)
    clean = _clean(root)
    assert synced == clean, _diff(synced, clean)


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
    "Core/__init__.py",
    "Core/Util.go",
    "Core/Util.py",
    "Core/x.go",
    "Core/Util/T.go",
    "Other.cs",
    "README.md",
)


def test_a_holder_is_a_file_whose_module_sits_above_the_go_modules() -> None:
    names = GoNameHolders("proj", _WALKED)
    assert names.candidates(["Core/Util.go"], skip=()) == {
        "Core.cs": {"proj.Core.Util"},
        "Core/__init__.py": {"proj.Core.Util"},
    }
    # A Go file above another Go file's module is a holder too (its
    # receiver methods); a file beside it, or under it, never is.
    assert names.candidates(["Core/Util/T.go"], skip={"Core.cs"}) == {
        "Core/__init__.py": {"proj.Core.Util.T"},
        "Core/Util.go": {"proj.Core.Util.T"},
        "Core/Util.py": {"proj.Core.Util.T"},
    }
    # Asked once per sync: the closure asks again each round.
    assert names.candidates(["Core/Util.go"], skip=()) == {}


def test_a_holder_counts_only_with_a_name_under_the_module() -> None:
    names = GoNameHolders("proj", _WALKED)
    wanted = names.candidates(["Core/Util.go"], skip=())
    rows = [
        {cs.KEY_PATH: "Core.cs", cs.KEY_QUALIFIED_NAME: "proj.Core.Util.Helper"},
        {cs.KEY_PATH: "Core/__init__.py", cs.KEY_QUALIFIED_NAME: "proj.Core.Utility"},
    ]
    assert names.holders(rows, wanted) == {"Core.cs"}
    assert names.entangled == {"Core.cs", "Core/Util.go"}


def test_only_a_file_in_another_language_brings_in_the_go_files_under_it() -> None:
    names = GoNameHolders("proj", _WALKED)
    assert names.go_files_under(["Core.cs"]) == {
        "Core/Util.go",
        "Core/x.go",
        "Core/Util/T.go",
    }
    # A Go file's own names under another Go module are receiver methods,
    # which never take a function's or a type's name.
    assert names.go_files_under(["Core/Util.go"]) == set()
    assert names.go_files_under(["Other.cs", "README.md"]) == set()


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
    # Lifted once the graph is read back: the holder is an entry by then.
    registry.hold_unparsed(frozenset())
    assert registry.register_unique_qn("proj.Core.Util.Use", 6) == (
        "proj.Core.Util.Use"
    )
