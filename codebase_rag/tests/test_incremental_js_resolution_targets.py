"""A sync that adds, deletes or moves the file a JS/TS import names matches a
fresh index.

A bare specifier names a project file through a rule: a tsconfig `paths`
alias, the importer's `baseUrl`, or a workspace package's `name` and
`exports`. The workspace lookup remembered each specifier's answer for the
life of the updater, so the watcher and the MCP server, which hold one
updater across runs, re-parsed an importer against the layout of an earlier
run when a package's entry or an `exports` target was deleted, added or
moved since. A new updater, starting with nothing remembered, got it right.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

import pytest

from codebase_rag import constants as cs
from codebase_rag.checkout_state import state_file
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.tests.test_incremental_deleted_dependents import (
    _materialise,
    _snapshot,
)
from codebase_rag.tests.test_incremental_js_resolution_config import (
    _helper,
    _json,
    _run,
    _updater,
)
from evals.cgr_graph import _StatefulIngestor


class _Change(NamedTuple):
    # The tree before the sync and after it; a path missing on one side is
    # added or deleted by the sync.
    before: dict[str, str]
    after: dict[str, str]


def _importer(specifier: str, name: str = "run") -> str:
    return (
        f"import {{ {name} }} from '{specifier}'\n\n"
        f"export function start(): number {{\n  return {name}()\n}}\n"
    )


def _edited_importer(specifier: str) -> str:
    # The same import, re-parsed because the file itself changed.
    return f"{_importer(specifier)}\nexport const edited = true\n"


_PACKAGE = {"packages/a/package.json": _json({"name": "@acme/a"})}
_ENTRY = {"packages/a/src/index.ts": _run(1)}
_PACKAGE_ROOT_ENTRY = {"packages/a/index.ts": _run(2)}
# Keeps the folders an added file lands in there before the sync.
_SIBLING = {"packages/a/src/other.ts": _run(3), "app/other.ts": _run(4)}

# A held updater, re-parsing an importer, read its package's entry from the
# answer it remembered from an earlier run.
_WORKSPACE_LAYOUT_CHANGES = {
    "entry-deleted": _Change(
        {**_PACKAGE, **_ENTRY, **_SIBLING, "app/main.ts": _importer("@acme/a")},
        {**_PACKAGE, **_SIBLING, "app/main.ts": _importer("@acme/a")},
    ),
    "entry-moved": _Change(
        {**_PACKAGE, **_ENTRY, **_SIBLING, "app/main.ts": _importer("@acme/a")},
        {
            **_PACKAGE,
            **_PACKAGE_ROOT_ENTRY,
            **_SIBLING,
            "app/main.ts": _importer("@acme/a"),
        },
    ),
    "entry-added-importer-edited": _Change(
        {**_PACKAGE, **_SIBLING, "app/main.ts": _importer("@acme/a")},
        {**_PACKAGE, **_ENTRY, **_SIBLING, "app/main.ts": _edited_importer("@acme/a")},
    ),
}

_ALIAS = {
    "tsconfig.json": _json({"compilerOptions": {"paths": {"@lib/*": ["src/lib/*"]}}})
}
_BASE_URL = {"tsconfig.json": _json({"compilerOptions": {"baseUrl": "src"}})}
_EXPORTS = {
    "packages/a/package.json": _json(
        {"name": "@acme/a", "exports": {"./sub": "./src/impl/sub.ts"}}
    )
}
_LIB_SIBLING = {"src/lib/other.ts": _helper(3), "packages/a/src/impl/other.ts": _run(5)}
_UTIL = {"src/lib/util.ts": _helper(1)}
_SUB = {"packages/a/src/sub.ts": _run(1)}
_IMPL_SUB = {"packages/a/src/impl/sub.ts": _run(1)}


def _left(
    rules: dict[str, str], target: dict[str, str], importer: dict[str, str]
) -> _Change:
    # The importer resolved to `target`, which the sync deletes.
    unchanged = {**rules, **_LIB_SIBLING, **_SIBLING, **importer}
    return _Change({**unchanged, **target}, unchanged)


_ALIAS_IMPORTER = {"src/app.ts": _importer("@lib/util", "helper")}
_BASE_URL_IMPORTER = {"src/app.ts": _importer("lib/util", "helper")}
_SUBPATH_IMPORTER = {"app/main.ts": _importer("@acme/a/sub")}

# The importer is unchanged on disk: only the file its import names goes.
# Its edge into that file re-parses it, and a held updater must not answer
# from the layout it remembered.
_DELETED_TARGETS = {
    "alias-target-deleted": _left(_ALIAS, _UTIL, _ALIAS_IMPORTER),
    "base-url-target-deleted": _left(_BASE_URL, _UTIL, _BASE_URL_IMPORTER),
    "package-subpath-deleted": _left({**_PACKAGE, **_ENTRY}, _SUB, _SUBPATH_IMPORTER),
    "exports-target-deleted": _left(_EXPORTS, _IMPL_SUB, _SUBPATH_IMPORTER),
}


def _stamp_after_cache(root: Path, rel: str, text: str | None) -> None:
    # Stamped past the hash cache, whose mtime the incremental pass trusts:
    # the file for an edit, every folder above it for an addition or a
    # deletion.
    stamp = state_file(root, cs.HASH_CACHE_FILENAME).stat().st_mtime + 1
    path = root / rel
    if text is None:
        path.unlink()
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        os.utime(path, (stamp, stamp))
    for folder in (path.parent, *path.parent.parents):
        if folder.is_relative_to(root):
            os.utime(folder, (stamp, stamp))


def _apply(root: Path, change: _Change) -> tuple[list[str], list[str]]:
    # Writes the sync's change, and returns the files it wrote and deleted.
    written = sorted(
        rel for rel, text in change.after.items() if change.before.get(rel) != text
    )
    deleted = sorted(rel for rel in change.before if rel not in change.after)
    for rel in written:
        _stamp_after_cache(root, rel, change.after[rel])
    for rel in deleted:
        _stamp_after_cache(root, rel, None)
    return written, deleted


def _sync(
    updater: Callable[[], GraphUpdater],
    mode: str,
    written: list[str],
    deleted: list[str],
) -> None:
    if mode == "run":
        updater().run(force=False)
    else:
        updater().reingest(written, deleted=deleted)


# The updater the sync runs on: the one that indexed (as the watcher and the
# MCP server hold it) or a new one (as `cgr` builds per command).
_MODES = [
    ("held", "run"),
    ("held", "reingest"),
    ("fresh", "run"),
    ("fresh", "reingest"),
]


def _assert_sync_matches_fresh(
    temp_repo: Path, change: _Change, kind: str, mode: str
) -> None:
    root = temp_repo / "proj"
    _materialise(root, change.before)
    store = _StatefulIngestor()
    held = _updater(store, root)
    held.run(force=True)
    before = _snapshot(store)

    written, deleted = _apply(root, change)
    _sync(
        (lambda: held) if kind == "held" else (lambda: _updater(store, root)),
        mode,
        written,
        deleted,
    )

    clean_root = temp_repo / "clean" / "proj"
    clean_root.parent.mkdir()
    _materialise(clean_root, change.after)
    clean = _StatefulIngestor()
    _updater(clean, clean_root).run(force=True)

    synced, fresh = _snapshot(store), _snapshot(clean)
    # Each change must move an edge, or the comparison holds trivially.
    assert before != fresh
    assert synced == fresh, sorted(synced[1] ^ fresh[1])


@pytest.mark.parametrize(
    ("updater_kind", "mode"), _MODES, ids=[f"{u}-{m}" for u, m in _MODES]
)
@pytest.mark.parametrize(
    "change",
    list(_WORKSPACE_LAYOUT_CHANGES.values()),
    ids=list(_WORKSPACE_LAYOUT_CHANGES),
)
def test_a_sync_after_a_package_entry_moves_matches_a_fresh_index(
    temp_repo: Path, change: _Change, updater_kind: str, mode: str
) -> None:
    _assert_sync_matches_fresh(temp_repo, change, updater_kind, mode)


@pytest.mark.parametrize(
    ("updater_kind", "mode"), _MODES, ids=[f"{u}-{m}" for u, m in _MODES]
)
@pytest.mark.parametrize(
    "change", list(_DELETED_TARGETS.values()), ids=list(_DELETED_TARGETS)
)
def test_a_sync_that_deletes_an_import_target_matches_a_fresh_index(
    temp_repo: Path, change: _Change, updater_kind: str, mode: str
) -> None:
    _assert_sync_matches_fresh(temp_repo, change, updater_kind, mode)
