"""A deleted Go file's return types must leave with it.

A call's receiver is typed by the first return type of the Go free function
that assigned it, looked up by package and name. On a reused updater a
deleted file's return types once persisted (issue #1668): a surviving or new
sibling defining a free function of the same name lost to the stale entry, so
a call through its result bound the deleted function's type.

Each test deletes a file on an updater that indexed it, syncs, and holds the
graph to what a clean index of the files left gives, by an incremental run
and by a re-ingest, on whichever engine indexes Go.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from codebase_rag import constants as cs
from codebase_rag.checkout_state import state_file
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from evals.cgr_graph import _StatefulIngestor

TYPES_GO = (
    "package pkg\n\n"
    "type A struct{}\n\nfunc (A) M() {}\n\n"
    "type B struct{}\n\nfunc (B) N() {}\n\n"
    "type C struct{}\n\nfunc (C) M() {}\n"
)
A_GO = "package pkg\n\nfunc New() *A { return &A{} }\n"
B_GO = "package pkg\n\nfunc Make() *B { return &B{} }\n"
C_GO = "package pkg\n\nfunc New() *C { return &C{} }\n"
USER_GO = "package pkg\n\nfunc Use() {\n\tx := New()\n\tx.M()\n}\n"
MAKER_GO = "package pkg\n\nfunc UseB() {\n\ty := Make()\n\ty.N()\n}\n"

HOWS = ["incremental", "reingest"]


def _updater(store: _StatefulIngestor, root: Path) -> GraphUpdater:
    parsers, queries = load_parsers()
    if cs.SupportedLanguage.GO not in parsers:
        pytest.skip("go parser not available")
    return GraphUpdater(
        ingestor=store,
        repo_path=root,
        parsers=parsers,
        queries=queries,
        project_name="proj",
        skip_embeddings=True,
    )


def _write(root: Path, files: dict[str, str]) -> Path:
    for rel, text in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return root


def _calls(store: _StatefulIngestor) -> set[tuple[str, str]]:
    return {
        (str(key[1]), str(key[4]))
        for key in store.keyed_edges
        if key[2] == cs.RelationshipType.CALLS.value
    }


def _callees(store: _StatefulIngestor, caller: str) -> set[str]:
    return {callee for source, callee in _calls(store) if source == caller}


def _sync(
    store: _StatefulIngestor,
    root: Path,
    how: str,
    deleted: str,
    added: dict[str, str],
) -> GraphUpdater:
    # Index, then delete `deleted` and write `added` on the same updater, as
    # the watcher does, and sync by the way `how` names.
    updater = _updater(store, root)
    updater.run(force=True)
    cache_mtime = state_file(root, cs.HASH_CACHE_FILENAME).stat().st_mtime
    (root / deleted).unlink()
    for rel, text in added.items():
        path = root / rel
        path.write_text(text, encoding="utf-8")
        os.utime(path, (cache_mtime + 1, cache_mtime + 1))
    if how == "incremental":
        updater.run(force=False)
    else:
        updater.reingest(list(added), deleted=[deleted])
    store.flush_all()
    return updater


def _clean(root: Path) -> _StatefulIngestor:
    store = _StatefulIngestor()
    _updater(store, root).run(force=True)
    store.flush_all()
    return store


@pytest.mark.parametrize("how", HOWS)
def test_a_deleted_go_files_return_types_are_forgotten(
    temp_repo: Path, how: str
) -> None:
    """Delete `a.go` and give its `New` to a new sibling: `Use` follows it.

    `x := New()` typed `x` by the deleted file's `New` while its entry
    lingered, so `x.M()` bound A's method rather than C's.
    """
    root = _write(
        temp_repo / "proj",
        {
            "pkg/types.go": TYPES_GO,
            "pkg/a.go": A_GO,
            "pkg/user.go": USER_GO,
        },
    )
    store = _StatefulIngestor()
    probe = _clean(root)
    assert _callees(probe, "proj.pkg.user.Use") == {
        "proj.pkg.a.New",
        "proj.pkg.types.A.M",
    }, "fixture guard: the first index did not type x by New's result"

    _sync(store, root, how, "pkg/a.go", {"pkg/c.go": C_GO})

    assert _callees(store, "proj.pkg.user.Use") == {
        "proj.pkg.c.New",
        "proj.pkg.types.C.M",
    }, _calls(store)
    assert _calls(store) == _calls(_clean(root))


@pytest.mark.parametrize("how", HOWS)
def test_a_lookup_after_the_delete_no_longer_answers(temp_repo: Path, how: str) -> None:
    """With no sibling, `x` is typed by nothing the deleted file declared.

    Here the deleted `New` returns C. Untyped, `x.M()` is left to the
    name-only lookup, which takes A's `M`, the first by name; the deleted
    file's lingering entry typed `x` as C and bound C's.
    """
    root = _write(
        temp_repo / "proj",
        {
            "pkg/types.go": TYPES_GO,
            "pkg/a.go": C_GO,
            "pkg/user.go": USER_GO,
        },
    )
    store = _StatefulIngestor()

    _sync(store, root, how, "pkg/a.go", {})

    assert _callees(store, "proj.pkg.user.Use") == {"proj.pkg.types.A.M"}, _calls(store)
    assert _calls(store) == _calls(_clean(root))


@pytest.mark.parametrize("how", HOWS)
def test_another_files_entries_survive_the_delete(temp_repo: Path, how: str) -> None:
    """The control: only the deleted file's return types go, not the package's."""
    root = _write(
        temp_repo / "proj",
        {
            "pkg/types.go": TYPES_GO,
            "pkg/a.go": A_GO,
            "pkg/b.go": B_GO,
            "pkg/maker.go": MAKER_GO,
        },
    )
    store = _StatefulIngestor()

    _sync(store, root, how, "pkg/a.go", {})

    assert _callees(store, "proj.pkg.maker.UseB") == {
        "proj.pkg.b.Make",
        "proj.pkg.types.B.N",
    }, _calls(store)
    assert _calls(store) == _calls(_clean(root))
