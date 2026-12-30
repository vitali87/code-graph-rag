"""A sync that adds, deletes or moves the file a JS/TS import names matches a
fresh index.

A bare specifier names a project file through a rule: a tsconfig `paths`
alias, the importer's `baseUrl`, or a workspace package's `name` and
`exports`. The workspace lookup remembered each specifier's answer for the
life of the updater, so the watcher and the MCP server, which hold one
updater across runs, re-parsed an importer against the layout of an earlier
run when a package's entry or an `exports` target was deleted, added or
moved since. A new updater, starting with nothing remembered, got it right.

An importer whose import named no file yet was re-parsed, when a sync added
the file, only if the specifier was relative: a package or alias import
stayed external, with a held updater or a new one.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import NamedTuple

import pytest

from codebase_rag import constants as cs
from codebase_rag import engine_frame
from codebase_rag.checkout_state import state_file
from codebase_rag.graph_updater import GraphUpdater, ReingestAborted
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
from codebase_rag.trace.carry import CapturedTraceEdge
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


def _waiting(
    rules: dict[str, str], target: dict[str, str], importer: dict[str, str]
) -> _Change:
    # The importer waits for `target`, which the sync adds.
    unchanged = {**rules, **_LIB_SIBLING, **_SIBLING, **importer}
    return _Change(unchanged, {**unchanged, **target})


_ALIAS_IMPORTER = {"src/app.ts": _importer("@lib/util", "helper")}
_DYNAMIC_IMPORTER = {
    "src/app.ts": (
        "export async function start() {\n"
        "  const { helper } = await import('@lib/util')\n"
        "  return helper()\n}\n"
    )
}
_BASE_URL_IMPORTER = {"src/app.ts": _importer("lib/util", "helper")}
_SUBPATH_IMPORTER = {"app/main.ts": _importer("@acme/a/sub")}
_ENTRY_IMPORTER = {"app/main.ts": _importer("@acme/a")}
_REQUIRE_IMPORTER = {
    "app/main.js": (
        "const { run } = require('@acme/a/sub')\n\n"
        "function start() {\n  return run()\n}\n\nmodule.exports = { start }\n"
    )
}

# The importer is unchanged on disk: only the file its import names goes.
# Its edge into that file re-parses it, and a held updater must not answer
# from the layout it remembered.
_DELETED_TARGETS = {
    "dynamic-alias-deleted": _left(_ALIAS, _UTIL, _DYNAMIC_IMPORTER),
    "alias-target-deleted": _left(_ALIAS, _UTIL, _ALIAS_IMPORTER),
    "base-url-target-deleted": _left(_BASE_URL, _UTIL, _BASE_URL_IMPORTER),
    "package-subpath-deleted": _left({**_PACKAGE, **_ENTRY}, _SUB, _SUBPATH_IMPORTER),
    "exports-target-deleted": _left(_EXPORTS, _IMPL_SUB, _SUBPATH_IMPORTER),
}


# The importer is unchanged on disk: only the file its import waits for
# comes. Nothing leads from that file to it but the specifier it recorded.
_ADDED_TARGETS = {
    "dynamic-alias-added": _waiting(_ALIAS, _UTIL, _DYNAMIC_IMPORTER),
    "alias-target-added": _waiting(_ALIAS, _UTIL, _ALIAS_IMPORTER),
    "base-url-target-added": _waiting(_BASE_URL, _UTIL, _BASE_URL_IMPORTER),
    "package-subpath-added": _waiting({**_PACKAGE, **_ENTRY}, _SUB, _SUBPATH_IMPORTER),
    "package-entry-added": _waiting(_PACKAGE, _ENTRY, _ENTRY_IMPORTER),
    "exports-target-added": _waiting(_EXPORTS, _IMPL_SUB, _SUBPATH_IMPORTER),
    "require-subpath-added": _waiting({**_PACKAGE, **_ENTRY}, _SUB, _REQUIRE_IMPORTER),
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


@pytest.mark.parametrize(
    ("updater_kind", "mode"), _MODES, ids=[f"{u}-{m}" for u, m in _MODES]
)
@pytest.mark.parametrize(
    "change", list(_ADDED_TARGETS.values()), ids=list(_ADDED_TARGETS)
)
def test_a_sync_that_adds_the_file_an_import_waits_for_matches_a_fresh_index(
    temp_repo: Path, change: _Change, updater_kind: str, mode: str
) -> None:
    _assert_sync_matches_fresh(temp_repo, change, updater_kind, mode)


def _recorded(store: _StatefulIngestor, path: str) -> list[str]:
    # The specifiers the module at `path` recorded as naming no file yet.
    return next(
        list(props.get(cs.KEY_UNRESOLVED_SPECIFIERS) or [])
        for (label, _uid), props in store.nodes.items()
        if label == cs.NodeLabel.MODULE.value and props.get(cs.KEY_PATH) == path
    )


_RECORDING_IMPORTER = (
    "import { helper } from '@lib/util'\n"
    "import { helper as there } from '@lib/other'\n"
    "import { run } from '@acme/a/sub'\n"
    "import debounce from 'lodash'\n\n"
    "export function start(): number {\n"
    "  return helper() + there() + run() + debounce()\n}\n"
)


def test_only_a_bare_specifier_a_rule_maps_to_a_missing_file_is_recorded(
    temp_repo: Path,
) -> None:
    # `@lib/other` names a file, and no rule maps `lodash` anywhere in the
    # repository, so neither waits on a file; the other two do until one
    # comes, and the sync records what a fresh index records.
    files = {
        **_ALIAS,
        **_PACKAGE,
        **_ENTRY,
        **_LIB_SIBLING,
        "src/app.ts": _RECORDING_IMPORTER,
    }
    root = temp_repo / "proj"
    _materialise(root, files)
    store = _StatefulIngestor()
    updater = _updater(store, root)
    updater.run(force=True)
    assert sorted(_recorded(store, "src/app.ts")) == ["@acme/a/sub", "@lib/util"]

    _apply(root, _Change(files, {**files, **_UTIL}))
    updater.run(force=False)

    assert _recorded(store, "src/app.ts") == ["@acme/a/sub"]


# Importers waiting on files by every rule, and files a sync adds that none
# of them waits for. `baseUrl` maps every bare specifier of the files it
# governs, `lodash` and `react` included.
_WAITING_PROJECT = {
    "tsconfig.json": _json(
        {"compilerOptions": {"baseUrl": "src", "paths": {"@lib/*": ["lib/*"]}}}
    ),
    **_PACKAGE,
    **_ENTRY,
    **_LIB_SIBLING,
    **_SIBLING,
    "src/app.ts": _RECORDING_IMPORTER,
    "app/main.ts": (
        "import { run } from '@acme/a/sub'\n"
        "import { render } from 'react'\n\n"
        "export function start(): number {\n  return run() + render()\n}\n"
    ),
}
_UNAWAITED = {
    "alias-folder": "src/lib/unrelated.ts",
    "package-folder": "packages/a/src/unrelated.ts",
    "base-url-folder": "src/unrelated.ts",
}


@pytest.mark.parametrize(
    ("updater_kind", "mode"), _MODES, ids=[f"{u}-{m}" for u, m in _MODES]
)
@pytest.mark.parametrize("added", list(_UNAWAITED.values()), ids=list(_UNAWAITED))
def test_a_sync_that_adds_a_file_no_import_waits_for_reparses_only_that_file(
    temp_repo: Path, added: str, updater_kind: str, mode: str
) -> None:
    root = temp_repo / "proj"
    _materialise(root, _WAITING_PROJECT)
    store = _StatefulIngestor()
    held = _updater(store, root)
    held.run(force=True)
    # The importers wait, so the lookup below has specifiers to weigh.
    assert _recorded(store, "app/main.ts") == ["@acme/a/sub", "react"]

    # A name nothing calls: a file defining one a module failed to resolve
    # re-parses that module by another rule (#1568).
    unawaited = "export function unrelated(): number {\n  return 6\n}\n"
    written, _deleted = _apply(
        root, _Change(_WAITING_PROJECT, {**_WAITING_PROJECT, added: unawaited})
    )
    updater = held if updater_kind == "held" else _updater(store, root)
    if mode == "run":
        updater.run(force=False)
        reparsed = updater._reparsed_file_keys
    else:
        report = updater.reingest(written)
        reparsed = {*report.reparsed, *report.affected}

    assert reparsed == {added}


class _Stopped(Exception):
    """The sync stopped once its deletes were in the graph."""


def _stop_after_the_delete(patch: pytest.MonkeyPatch, mode: str) -> None:
    if mode == "run":
        delete_subtrees = GraphUpdater._delete_stale_subtrees

        def deleted_then_stopped(self: GraphUpdater, keys: Iterable[str]) -> None:
            delete_subtrees(self, keys)
            raise _Stopped

        patch.setattr(GraphUpdater, "_delete_stale_subtrees", deleted_then_stopped)
        return
    delete_reingested = GraphUpdater._reingest_delete

    def reingest_deleted_then_stopped(
        self: GraphUpdater,
        reparse: dict[str, Path],
        gone: dict[str, Path],
        hashes: dict[str, str],
    ) -> None:
        delete_reingested(self, reparse, gone, hashes)
        raise _Stopped

    patch.setattr(GraphUpdater, "_reingest_delete", reingest_deleted_then_stopped)


_STOPPED_CHANGES = {**_ADDED_TARGETS, **_DELETED_TARGETS}


@pytest.mark.parametrize("mode", ["run", "reingest"])
@pytest.mark.parametrize(
    "change", list(_STOPPED_CHANGES.values()), ids=list(_STOPPED_CHANGES)
)
def test_a_sync_stopped_after_its_deletes_is_finished_by_the_next_one(
    temp_repo: Path, monkeypatch: pytest.MonkeyPatch, change: _Change, mode: str
) -> None:
    # The importer, unchanged on disk, re-parses because of another file, and
    # the sync finds it from rows of its own the delete removes: its
    # specifier waiting for a file, or its edge into one. Stopped there, the
    # sync left the next one nothing to find it by, and its unchanged hash
    # kept it skipped (#3985 review).
    root = temp_repo / "proj"
    _materialise(root, change.before)
    store = _StatefulIngestor()
    _updater(store, root).run(force=True)
    written, deleted = _apply(root, change)

    with monkeypatch.context() as patch:
        _stop_after_the_delete(patch, mode)
        with pytest.raises(_Stopped):
            _sync(lambda: _updater(store, root), mode, written, deleted)
    _updater(store, root).run(force=False)

    clean_root = temp_repo / "clean" / "proj"
    clean_root.parent.mkdir()
    _materialise(clean_root, change.after)
    clean = _StatefulIngestor()
    _updater(clean, clean_root).run(force=True)
    synced, fresh = _snapshot(store), _snapshot(clean)
    assert synced == fresh, sorted(synced[1] ^ fresh[1])


def _unreadable_once_planned(patch: pytest.MonkeyPatch) -> None:
    # The hash cache reads as the sync starts, and turns unreadable for a
    # moment once the sync has captured what it rebuilds: when it is read
    # again to mark those files.
    planned: list[bool] = []
    capture = GraphUpdater._capture_trace_edges
    frame_read = engine_frame.frame_read_hash_cache
    read_bytes = Path.read_bytes

    def captured(self: GraphUpdater, keys: Iterable[str]) -> list[CapturedTraceEdge]:
        planned.append(True)
        return capture(self, keys)

    def frame_read_now(path: Path) -> tuple[dict[str, str], str | None]:
        if planned and path.name == cs.HASH_CACHE_FILENAME:
            return {}, "unreadable for now"
        return frame_read(path)

    def read_bytes_now(self: Path) -> bytes:
        if planned and self.name == cs.HASH_CACHE_FILENAME:
            raise PermissionError(f"{self.name} is unreadable for now")
        return read_bytes(self)

    patch.setattr(GraphUpdater, "_capture_trace_edges", captured)
    patch.setattr(engine_frame, "frame_read_hash_cache", frame_read_now)
    patch.setattr(Path, "read_bytes", read_bytes_now)


@pytest.mark.parametrize(
    ("mode", "aborted"), [("run", OSError), ("reingest", ReingestAborted)]
)
@pytest.mark.parametrize(
    "change", list(_STOPPED_CHANGES.values()), ids=list(_STOPPED_CHANGES)
)
def test_a_sync_that_cannot_read_its_cache_to_mark_stops_before_its_deletes(
    temp_repo: Path,
    monkeypatch: pytest.MonkeyPatch,
    change: _Change,
    mode: str,
    aborted: type[Exception],
) -> None:
    # The mark in the hash cache is all the next sync finds an unchanged file
    # whose subtree the delete removes by. A sync that could not read the
    # cache to mark it deleted all the same, and stopped there, it left the
    # file skipped for good once the cache read again (#3985 review). It
    # stops before the delete instead.
    root = temp_repo / "proj"
    _materialise(root, change.before)
    store = _StatefulIngestor()
    _updater(store, root).run(force=True)
    written, deleted = _apply(root, change)

    with monkeypatch.context() as patch:
        _unreadable_once_planned(patch)
        _stop_after_the_delete(patch, mode)
        with pytest.raises(aborted):
            _sync(lambda: _updater(store, root), mode, written, deleted)
    _updater(store, root).run(force=False)

    clean_root = temp_repo / "clean" / "proj"
    clean_root.parent.mkdir()
    _materialise(clean_root, change.after)
    clean = _StatefulIngestor()
    _updater(clean, clean_root).run(force=True)
    synced, fresh = _snapshot(store), _snapshot(clean)
    assert synced == fresh, sorted(synced[1] ^ fresh[1])


def test_unencodable_tsconfig_extends_is_ignored_without_raising(
    tmp_path: Path,
) -> None:
    from codebase_rag.parsers import import_processor as ip

    (tmp_path / "tsconfig.json").write_text(
        '{"extends": "./\\ud800", "compilerOptions": {"baseUrl": "src"}}',
        encoding="utf-8",
    )
    index = ip.load_tsconfig_index(tmp_path)
    assert index.extended.keys == frozenset()


def test_workspace_manifest_lstat_permission_error_is_marked_unreadable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from codebase_rag.parsers.js_ts import module_paths

    pkg_dir = tmp_path / "packages" / "a"
    pkg_dir.mkdir(parents=True)
    manifest = pkg_dir / cs.DEP_FILE_PACKAGE_JSON
    manifest.write_text('{"name": "@acme/a"}', encoding="utf-8")

    real_read = module_paths.read_checkout_bytes

    def deny_manifest(
        read_root: Path, path: Path | str, *args: object, **kwargs: object
    ) -> bytes:
        if Path(path) == manifest:
            raise PermissionError(13, "Permission denied", str(path))
        return real_read(read_root, path, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(module_paths, "read_checkout_bytes", deny_manifest)
    workspace = module_paths.discover_js_workspace(tmp_path)
    assert workspace.packages == []
    assert workspace.unread == [manifest]


def test_extensionless_extends_recorded_even_after_visit_budget_exhausted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from codebase_rag.parsers import import_processor as ip

    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    (tmp_path / "rules").mkdir()
    (tmp_path / "rules" / "base").write_text(
        '{"compilerOptions": {"baseUrl": "../src"}}', encoding="utf-8"
    )
    (tmp_path / "a" / "tsconfig.json").write_text(
        '{"extends": "../rules/base"}', encoding="utf-8"
    )
    (tmp_path / "b" / "tsconfig.json").write_text(
        '{"extends": "../rules/base"}', encoding="utf-8"
    )
    monkeypatch.setattr(cs, "TSCONFIG_EXTENDS_VISIT_BUDGET", 0)
    index = ip.load_tsconfig_index(tmp_path)
    assert index.extended.cut is True
    assert "rules/base" in index.extended.keys


def test_require_readable_hash_cache_distinguishes_corrupt_json_from_valid_dict(
    tmp_path: Path,
) -> None:
    from codebase_rag.graph_updater import _require_readable_hash_cache

    corrupt = tmp_path / "corrupt.json"
    corrupt.write_text("{not valid json", encoding="utf-8")
    _require_readable_hash_cache(corrupt)

    non_utf8 = tmp_path / "non_utf8.json"
    non_utf8.write_bytes(b"\xff\xfe")
    _require_readable_hash_cache(non_utf8)

    valid = tmp_path / "valid.json"
    valid.write_text('{"src/a.ts": "abc"}', encoding="utf-8")
    with pytest.raises(OSError):
        _require_readable_hash_cache(valid)
