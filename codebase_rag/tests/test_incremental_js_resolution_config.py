"""A sync after a tsconfig, jsconfig or package.json edit matches a fresh index.

A JS/TS import is resolved by rules read from those files: a tsconfig's
`paths` and `baseUrl` (its own or one an `extends` chain inherits), and each
workspace package's `name` and `exports`. The rules were read once per
updater, when its import processor was built, so the watcher and the MCP
server, which hold one updater across runs, kept their first run's rules
after an edit, even through a rebuild. A sync hashed the edited file, but no
rule re-parsed the unchanged JS/TS files whose imports it governs, so a
fresh updater left their old edges in place too (docs/reports/PHASE4_JSTS.md,
section 4).
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

import pytest

from codebase_rag import constants as cs
from codebase_rag.checkout_state import state_file
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.parsers import import_processor as ip
from codebase_rag.tests.test_incremental_deleted_dependents import (
    _materialise,
    _snapshot,
)
from codebase_rag.types_defs import JsonValue
from evals.cgr_graph import _StatefulIngestor


class _ConfigChange(NamedTuple):
    # Files that stay as they are, and the one config file that changes;
    # None for a file that is not there on that side of the change.
    files: dict[str, str]
    path: str
    before: str | None
    after: str | None


def _json(value: dict[str, JsonValue]) -> str:
    return json.dumps(value, indent=2)


def _helper(value: int) -> str:
    return f"export function helper(): number {{\n  return {value}\n}}\n"


def _run(value: int) -> str:
    return f"export function run(): number {{\n  return {value}\n}}\n"


_ALIASED = {
    "src/one/shared.ts": _helper(1),
    "src/two/shared.ts": _helper(2),
    "src/app.ts": (
        "import { helper } from '@lib/shared'\n\n"
        "export function main(): number {\n  return helper()\n}\n"
    ),
}


def _alias_to(folder: str) -> str:
    return _json({"compilerOptions": {"paths": {"@lib/*": [f"src/{folder}/*"]}}})


# `shared` is a bare specifier only the inherited `baseUrl` resolves, and the
# base is no file a tsconfig search finds by its name: only the `extends`
# chain leads to it.
_EXTENDED = {
    "src/one/shared.ts": _helper(1),
    "src/two/shared.ts": _helper(2),
    "src/app.ts": (
        "import { helper } from 'shared'\n\n"
        "export function main(): number {\n  return helper()\n}\n"
    ),
    "tsconfig.json": _json({"extends": "./configs/base.json"}),
}


def _base_url(folder: str) -> str:
    return _json({"compilerOptions": {"baseUrl": f"../src/{folder}"}})


_IMPORTER = (
    "import { run } from '@acme/a'\n\n"
    "export function start(): number {\n  return run()\n}\n"
)
_WORKSPACE = {"packages/a/src/index.ts": _run(1), "app/main.ts": _IMPORTER}
_EXPORTING = {
    "packages/a/src/one.ts": _run(1),
    "packages/a/src/two.ts": _run(2),
    "app/main.ts": _IMPORTER,
}


def _exports(target: str) -> str:
    return _json({"name": "@acme/a", "exports": {".": f"./src/{target}.ts"}})


_CHANGES = {
    "tsconfig-paths-edited": _ConfigChange(
        _ALIASED, "tsconfig.json", _alias_to("one"), _alias_to("two")
    ),
    "tsconfig-paths-added": _ConfigChange(
        _ALIASED, "tsconfig.json", None, _alias_to("two")
    ),
    "tsconfig-paths-deleted": _ConfigChange(
        _ALIASED, "tsconfig.json", _alias_to("one"), None
    ),
    "jsconfig-paths-edited": _ConfigChange(
        _ALIASED, "jsconfig.json", _alias_to("one"), _alias_to("two")
    ),
    "extended-base-url-edited": _ConfigChange(
        _EXTENDED, "configs/base.json", _base_url("one"), _base_url("two")
    ),
    "workspace-renamed-away": _ConfigChange(
        _WORKSPACE,
        "packages/a/package.json",
        _json({"name": "@acme/a"}),
        _json({"name": "@acme/renamed"}),
    ),
    "workspace-renamed-to": _ConfigChange(
        _WORKSPACE,
        "packages/a/package.json",
        _json({"name": "@acme/old"}),
        _json({"name": "@acme/a"}),
    ),
    "exports-edited": _ConfigChange(
        _EXPORTING, "packages/a/package.json", _exports("one"), _exports("two")
    ),
}


def _with(change: _ConfigChange, text: str | None) -> dict[str, str]:
    return change.files if text is None else {**change.files, change.path: text}


def _updater(store: _StatefulIngestor, root: Path) -> GraphUpdater:
    parsers, queries = load_parsers()
    return GraphUpdater(
        ingestor=store,
        repo_path=root,
        parsers=parsers,
        queries=queries,
        project_name="proj",
    )


def _write_after_cache(root: Path, rel: str, text: str | None) -> None:
    # Stamped past the hash cache, whose mtime the incremental pass trusts:
    # the file for an edit, its folders for an addition or a deletion.
    stamp = state_file(root, cs.HASH_CACHE_FILENAME).stat().st_mtime + 1
    path = root / rel
    if text is None:
        path.unlink()
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        os.utime(path, (stamp, stamp))
    for folder in (path.parent, root):
        os.utime(folder, (stamp, stamp))


def _sync(
    updater: Callable[[], GraphUpdater], mode: str, rel: str, deleted: bool
) -> None:
    match mode:
        case "run":
            updater().run(force=False)
        case "rebuild":
            updater().run(force=True)
        case _ if deleted:
            updater().reingest([], deleted=[rel])
        case _:
            updater().reingest([rel])


# The updater the sync runs on: the one that indexed (as the watcher and the
# MCP server hold it) or a new one (as `cgr` builds per command). A rebuild
# on a new updater reads the rules afresh by construction, so only the held
# one is asked for it.
_MODES = [
    ("held", "run"),
    ("held", "reingest"),
    ("held", "rebuild"),
    ("fresh", "run"),
    ("fresh", "reingest"),
]


@pytest.mark.parametrize(
    ("updater_kind", "mode"), _MODES, ids=[f"{u}-{m}" for u, m in _MODES]
)
@pytest.mark.parametrize("change", list(_CHANGES.values()), ids=list(_CHANGES))
def test_a_sync_after_a_resolution_config_change_matches_a_fresh_index(
    temp_repo: Path, change: _ConfigChange, updater_kind: str, mode: str
) -> None:
    root = temp_repo / "proj"
    _materialise(root, _with(change, change.before))
    store = _StatefulIngestor()
    held = _updater(store, root)
    held.run(force=True)
    before = _snapshot(store)

    _write_after_cache(root, change.path, change.after)
    _sync(
        (lambda: held) if updater_kind == "held" else (lambda: _updater(store, root)),
        mode,
        change.path,
        deleted=change.after is None,
    )

    clean_root = temp_repo / "clean" / "proj"
    clean_root.parent.mkdir()
    _materialise(clean_root, _with(change, change.after))
    clean = _StatefulIngestor()
    _updater(clean, clean_root).run(force=True)

    synced, fresh = _snapshot(store), _snapshot(clean)
    # Each change must move an edge, or the comparison holds trivially.
    assert before != fresh
    assert synced == fresh, sorted(synced[1] ^ fresh[1])


class _Reads:
    def __init__(self) -> None:
        self.tsconfig_searches: list[Path] = []
        self.workspace_walks: list[Path] = []
        self.target: ip.ImportProcessor | None = None

    def track(self, processor: ip.ImportProcessor) -> None:
        self.target = processor

    def clear(self) -> None:
        self.tsconfig_searches.clear()
        self.workspace_walks.clear()


@pytest.fixture
def counted_reads(monkeypatch: pytest.MonkeyPatch) -> _Reads:
    reads = _Reads()
    active: list[ip.ImportProcessor] = []
    find_tsconfigs = ip._find_tsconfig_files
    discover_packages = ip.discover_js_workspace_packages
    orig_tsconfig_rules = ip.ImportProcessor.tsconfig_rules.fget
    orig_extended_keys = ip.ImportProcessor._js_extended_config_keys
    orig_workspace_packages = ip.ImportProcessor.js_workspace_packages.fget
    assert orig_tsconfig_rules is not None
    assert orig_workspace_packages is not None

    def counted_find(repo_path: Path) -> list[Path]:
        if reads.target is None or (active and active[-1] is reads.target):
            reads.tsconfig_searches.append(repo_path)
        return find_tsconfigs(repo_path)

    def counted_discover(repo_path: Path) -> list[tuple[str, Path]]:
        if reads.target is None or (active and active[-1] is reads.target):
            reads.workspace_walks.append(repo_path)
        return discover_packages(repo_path)

    def wrapped_tsconfig_rules(self: ip.ImportProcessor) -> ip._TsconfigIndex:
        active.append(self)
        try:
            return orig_tsconfig_rules(self)
        finally:
            active.pop()

    def wrapped_extended_keys(self: ip.ImportProcessor) -> frozenset[str]:
        active.append(self)
        try:
            return orig_extended_keys(self)
        finally:
            active.pop()

    def wrapped_workspace_packages(self: ip.ImportProcessor) -> list[tuple[str, Path]]:
        active.append(self)
        try:
            return orig_workspace_packages(self)
        finally:
            active.pop()

    monkeypatch.setattr(ip, "_find_tsconfig_files", counted_find)
    monkeypatch.setattr(ip, "discover_js_workspace_packages", counted_discover)
    monkeypatch.setattr(
        ip.ImportProcessor, "tsconfig_rules", property(wrapped_tsconfig_rules)
    )
    monkeypatch.setattr(
        ip.ImportProcessor, "_js_extended_config_keys", wrapped_extended_keys
    )
    monkeypatch.setattr(
        ip.ImportProcessor,
        "js_workspace_packages",
        property(wrapped_workspace_packages),
    )
    return reads


# Edits no resolution rule is read from: a source file nothing imports, a
# JSON file no config names, and a tsconfig deeper than the search goes.
_UNRELATED_EDITS = {
    "source": ("src/two/shared.ts", _helper(3)),
    "data-json": ("fixtures/data.json", _json({"value": 2})),
    "deep-tsconfig": ("examples/deep/app/tsconfig.json", _alias_to("two")),
}


def _indexed_project(
    temp_repo: Path, counted_reads: _Reads | None = None
) -> tuple[Path, GraphUpdater]:
    root = temp_repo / "proj"
    _materialise(
        root,
        {
            **_ALIASED,
            **_WORKSPACE,
            "tsconfig.json": _alias_to("one"),
            "packages/a/package.json": _json({"name": "@acme/a"}),
            "fixtures/data.json": _json({"value": 1}),
            "examples/deep/app/tsconfig.json": _alias_to("one"),
        },
    )
    updater = _updater(_StatefulIngestor(), root)
    if counted_reads is not None:
        counted_reads.track(updater.factory.import_processor)
    updater.run(force=True)
    return root, updater


@pytest.mark.parametrize("mode", ["run", "reingest"])
@pytest.mark.parametrize(
    "edit", list(_UNRELATED_EDITS.values()), ids=list(_UNRELATED_EDITS)
)
def test_a_sync_with_no_config_change_reads_no_config_and_reparses_no_extra_file(
    temp_repo: Path, counted_reads: _Reads, edit: tuple[str, str], mode: str
) -> None:
    root, updater = _indexed_project(temp_repo, counted_reads)
    # The index read both, so none read below is one the sync skipped.
    assert counted_reads.tsconfig_searches
    assert counted_reads.workspace_walks
    counted_reads.clear()

    rel, text = edit
    _write_after_cache(root, rel, text)
    if mode == "run":
        updater.run(force=False)
        reparsed = updater._reparsed_file_keys
    else:
        report = updater.reingest([rel])
        reparsed = {*report.reparsed, *report.affected}

    assert counted_reads.tsconfig_searches == []
    assert counted_reads.workspace_walks == []
    assert reparsed == {rel}


@pytest.mark.skipif(os.name == "nt", reason="links need privileges on Windows")
def test_a_config_reingest_reads_no_importer_that_is_now_a_link_out_of_the_repo(
    temp_repo: Path,
) -> None:
    # A config edit makes every JS/TS module the graph holds a waiter. One
    # that is now a link must not be read through it: an explicit re-ingest
    # of that path is refused, and a waiter is no back door (#3983 review).
    root = temp_repo / "proj"
    _materialise(root, {**_ALIASED, "tsconfig.json": _alias_to("one")})
    updater = _updater(_StatefulIngestor(), root)
    updater.run(force=True)

    outside = temp_repo / "outside.ts"
    outside.write_text("export function leaked(): number {\n  return 9\n}\n")
    app = root / "src" / "app.ts"
    app.unlink()
    app.symlink_to(outside)
    _write_after_cache(root, "tsconfig.json", _alias_to("two"))

    report = updater.reingest(["tsconfig.json"])

    assert "src/app.ts" not in {*report.reparsed, *report.affected}
    assert "src/one/shared.ts" in report.affected


def test_classifying_an_unrelated_edit_does_not_load_full_tsconfig_rules(
    temp_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = temp_repo / "proj"
    _materialise(
        root,
        {
            "tsconfig.json": _json({"extends": "./configs/base.json"}),
            "configs/base.json": _base_url("one"),
            "main.py": "def run() -> int:\n    return 1\n",
        },
    )
    updater = _updater(_StatefulIngestor(), root)

    def fail_full_load(_repo_path: Path) -> object:
        raise AssertionError(
            "full tsconfig rules should not load for an unrelated edit"
        )

    monkeypatch.setattr(ip, "_load_tsconfig_index", fail_full_load)

    assert not updater.factory.import_processor.reads_js_resolution_config("main.py")
    assert updater.factory.import_processor.reads_js_resolution_config(
        "configs/base.json"
    )
    assert updater.factory.import_processor._tsconfig_rules is None


@pytest.mark.skipif(os.name == "nt", reason="links need privileges on Windows")
def test_a_config_reingest_rejects_waiters_beneath_a_linked_directory(
    temp_repo: Path,
) -> None:
    root = temp_repo / "proj"
    _materialise(
        root,
        {
            **_ALIASED,
            "shared/app.ts": "export function fromShared(): number {\n  return 7\n}\n",
            "tsconfig.json": _alias_to("one"),
        },
    )
    store = _StatefulIngestor()
    updater = _updater(store, root)
    updater.run(force=True)

    # Replace `src/` with a directory symlink to `shared/` and re-ingest only
    # `tsconfig.json`: the config waiter must not traverse `src/app.ts` through
    # the linked directory.
    src_dir = root / "src"
    for child in sorted(src_dir.rglob("*"), reverse=True):
        if child.is_file() or child.is_symlink():
            child.unlink()
        else:
            child.rmdir()
    src_dir.rmdir()
    src_dir.symlink_to(root / "shared")
    _write_after_cache(root, "tsconfig.json", _alias_to("two"))

    report = updater.reingest(["tsconfig.json"])

    assert "src/app.ts" not in {*report.reparsed, *report.affected}
    assert "src/one/shared.ts" not in {*report.reparsed, *report.affected}


@pytest.mark.parametrize("mode", ["run", "reingest"])
@pytest.mark.parametrize("failure", ["query_error", "registry_unread"])
def test_a_failed_module_lookup_aborts_config_sync_without_committing(
    temp_repo: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    failure: str,
) -> None:
    root = temp_repo / "proj"
    _materialise(root, {**_ALIASED, "tsconfig.json": _alias_to("one")})
    store = _StatefulIngestor()
    updater = _updater(store, root)
    updater.run(force=True)
    before = _snapshot(store)

    _write_after_cache(root, "tsconfig.json", _alias_to("two"))
    failing = _updater(store, root)
    if failure == "query_error":

        def fail_rows() -> list[dict[str, object]]:
            raise RuntimeError("transient db error")

        monkeypatch.setattr(failing, "_project_module_rows", fail_rows)
    else:

        def mark_unread() -> list[dict[str, object]]:
            failing._registry_unread = True
            return []

        monkeypatch.setattr(failing, "_project_module_rows", mark_unread)

    action = (
        (lambda: failing.run(force=False))
        if mode == "run"
        else (lambda: failing.reingest(["tsconfig.json"]))
    )
    with pytest.raises(RuntimeError):
        action()

    # Neither the graph nor the hash cache committed the config edit, so the
    # next healthy sync still picks up the change and refreshes `src/app.ts`.
    assert _snapshot(store) == before
    _updater(store, root).run(force=False)

    clean_root = temp_repo / "clean" / "proj"
    clean_root.parent.mkdir()
    _materialise(clean_root, {**_ALIASED, "tsconfig.json": _alias_to("two")})
    clean = _StatefulIngestor()
    _updater(clean, clean_root).run(force=True)
    assert _snapshot(store) == _snapshot(clean)


@pytest.mark.parametrize("mode", ["run", "reingest"])
def test_an_excluded_inherited_config_refreshes_importers_without_indexing_itself(
    temp_repo: Path, mode: str
) -> None:
    files = {
        "src/one/shared.ts": _helper(1),
        "src/two/shared.ts": _helper(2),
        "src/app.ts": (
            "import { helper } from 'shared'\n\n"
            "export function main(): number {\n  return helper()\n}\n"
        ),
        "tsconfig.json": _json({"extends": "./settings/base.json"}),
        "settings/base.json": _base_url("one"),
    }
    root = temp_repo / "proj"
    _materialise(root, files)
    store = _StatefulIngestor()
    parsers, queries = load_parsers()
    excludes = frozenset({"settings"})

    def make_updater(ingestor: _StatefulIngestor, repo_root: Path) -> GraphUpdater:
        return GraphUpdater(
            ingestor=ingestor,
            repo_path=repo_root,
            parsers=parsers,
            queries=queries,
            project_name="proj",
            exclude_paths=excludes,
        )

    make_updater(store, root).run(force=True)
    before = _snapshot(store)

    _write_after_cache(root, "settings/base.json", _base_url("two"))
    if mode == "run":
        make_updater(store, root).run(force=False)
    else:
        report = make_updater(store, root).reingest(["settings/base.json"])
        assert "settings/base.json" in report.skipped
        assert "src/app.ts" in report.affected

    clean_root = temp_repo / "clean" / "proj"
    clean_root.parent.mkdir()
    _materialise(clean_root, {**files, "settings/base.json": _base_url("two")})
    clean = _StatefulIngestor()
    make_updater(clean, clean_root).run(force=True)

    synced, fresh = _snapshot(store), _snapshot(clean)
    assert before != fresh
    assert synced == fresh, sorted(synced[1] ^ fresh[1])
    assert all("settings/base.json" not in str(node) for node in store.nodes.values())


@pytest.mark.parametrize("held", [False, True])
def test_an_unrelated_reingest_preserves_pending_excluded_config_change(
    temp_repo: Path, held: bool
) -> None:
    files = {
        "src/one/shared.ts": _helper(1),
        "src/two/shared.ts": _helper(2),
        "src/app.ts": (
            "import { helper } from 'shared'\n\n"
            "export function main(): number {\n  return helper()\n}\n"
        ),
        "tsconfig.json": _json({"extends": "./settings/base.json"}),
        "settings/base.json": _base_url("one"),
        "unrelated.py": "def run() -> int:\n    return 1\n",
    }
    root = temp_repo / "proj"
    _materialise(root, files)
    store = _StatefulIngestor()
    parsers, queries = load_parsers()
    excludes = frozenset({"settings"})

    def make_updater(ingestor: _StatefulIngestor, repo_root: Path) -> GraphUpdater:
        return GraphUpdater(
            ingestor=ingestor,
            repo_path=repo_root,
            parsers=parsers,
            queries=queries,
            project_name="proj",
            exclude_paths=excludes,
        )

    updater = make_updater(store, root)
    updater.run(force=True)
    before = _snapshot(store)

    _write_after_cache(root, "settings/base.json", _base_url("two"))
    _write_after_cache(root, "unrelated.py", "def run() -> int:\n    return 2\n")

    scoped = updater if held else make_updater(store, root)
    report = scoped.reingest(["unrelated.py"])
    assert report.reparsed == ("unrelated.py",)
    assert "src/app.ts" not in report.affected

    # The unrelated re-ingest did not refresh JS/TS importers, so the saved
    # excluded-config hash stays at `one` and the next sync picks up `two`.
    (updater if held else make_updater(store, root)).run(force=False)

    clean_root = temp_repo / "clean" / "proj"
    clean_root.parent.mkdir()
    _materialise(
        clean_root,
        {
            **files,
            "settings/base.json": _base_url("two"),
            "unrelated.py": "def run() -> int:\n    return 2\n",
        },
    )
    clean = _StatefulIngestor()
    make_updater(clean, clean_root).run(force=True)

    synced, fresh = _snapshot(store), _snapshot(clean)
    assert before != fresh
    assert synced == fresh, sorted(synced[1] ^ fresh[1])


@pytest.mark.parametrize("mode", ["run", "reingest"])
def test_excluded_config_persists_digest_resolved_against_across_mid_run_edit(
    temp_repo: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    files = {
        "src/one/shared.ts": _helper(1),
        "src/two/shared.ts": _helper(2),
        "src/three/shared.ts": _helper(3),
        "src/app.ts": (
            "import { helper } from 'shared'\n\n"
            "export function main(): number {\n  return helper()\n}\n"
        ),
        "tsconfig.json": _json({"extends": "./settings/base.json"}),
        "settings/base.json": _base_url("one"),
    }
    root = temp_repo / "proj"
    _materialise(root, files)
    store = _StatefulIngestor()
    parsers, queries = load_parsers()
    excludes = frozenset({"settings"})

    def make_updater(ingestor: _StatefulIngestor, repo_root: Path) -> GraphUpdater:
        return GraphUpdater(
            ingestor=ingestor,
            repo_path=repo_root,
            parsers=parsers,
            queries=queries,
            project_name="proj",
            exclude_paths=excludes,
        )

    if mode == "run":
        make_updater(store, root).run(force=True)
        updater = make_updater(store, root)
        orig_stash = updater._stash_js_excluded_config_hashes

        def mutate_before_stash(is_full_build: bool, touched_keys: set[str]) -> None:
            _write_after_cache(root, "settings/base.json", _base_url("two"))
            orig_stash(is_full_build, touched_keys)

        monkeypatch.setattr(
            updater, "_stash_js_excluded_config_hashes", mutate_before_stash
        )
        updater.run(force=True)
        final_target = "two"
    else:
        make_updater(store, root).run(force=True)
        _write_after_cache(root, "settings/base.json", _base_url("two"))
        updater = make_updater(store, root)
        orig_refresh = updater._reingest_refresh_js_config_hashes

        def mutate_before_refresh(touched_keys: tuple[str, ...]) -> None:
            _write_after_cache(root, "settings/base.json", _base_url("three"))
            orig_refresh(touched_keys)

        monkeypatch.setattr(
            updater, "_reingest_refresh_js_config_hashes", mutate_before_refresh
        )
        updater.reingest(["settings/base.json"])
        final_target = "three"

    before_follow_up = _snapshot(store)
    make_updater(store, root).run(force=False)

    clean_root = temp_repo / "clean" / "proj"
    clean_root.parent.mkdir()
    _materialise(clean_root, {**files, "settings/base.json": _base_url(final_target)})
    clean = _StatefulIngestor()
    make_updater(clean, clean_root).run(force=True)

    synced, fresh = _snapshot(store), _snapshot(clean)
    assert before_follow_up != fresh
    assert synced == fresh, sorted(synced[1] ^ fresh[1])


def test_excluded_config_ledger_is_never_adopted_and_rejects_outside_paths(
    temp_repo: Path,
) -> None:
    outside = temp_repo / "secret.txt"
    outside.write_text("top secret\n", encoding="utf-8")
    root = temp_repo / "proj"
    root.mkdir()
    (root / "src").mkdir()
    (root / "src" / "a.ts").write_text("export const x = 1\n", encoding="utf-8")
    # Contributor-planted ledger in checkout root must never be adopted.
    planted = root / cs.JS_CONFIG_STATE_FILENAME
    planted.write_text(json.dumps({"../secret.txt": "fake"}), encoding="utf-8")

    store = _StatefulIngestor()
    updater = _updater(store, root)
    assert not (updater.state_dir / cs.JS_CONFIG_STATE_FILENAME).exists()
    assert updater._js_excluded_config_digest("../secret.txt") == ""
    assert updater._js_excluded_config_digest(str(outside)) == ""


def test_corrupt_excluded_config_ledger_triggers_refresh_not_in_sync(
    temp_repo: Path,
) -> None:
    files = {
        "src/one/shared.ts": _helper(1),
        "src/two/shared.ts": _helper(2),
        "src/app.ts": (
            "import { helper } from 'shared'\n\n"
            "export function main(): number {\n  return helper()\n}\n"
        ),
        "tsconfig.json": _json({"extends": "./settings/base.json"}),
        "settings/base.json": _base_url("one"),
    }
    root = temp_repo / "proj"
    _materialise(root, files)
    store = _StatefulIngestor()
    parsers, queries = load_parsers()
    excludes = frozenset({"settings"})

    def make_updater() -> GraphUpdater:
        return GraphUpdater(
            ingestor=store,
            repo_path=root,
            parsers=parsers,
            queries=queries,
            project_name="proj",
            exclude_paths=excludes,
        )

    make_updater().run(force=True)
    # Corrupt the ledger and edit the excluded base: sync must still refresh.
    state_file(root, cs.JS_CONFIG_STATE_FILENAME).write_text(
        "{truncated", encoding="utf-8"
    )
    _write_after_cache(root, "settings/base.json", _base_url("two"))
    make_updater().run(force=False)

    clean_root = temp_repo / "clean" / "proj"
    clean_root.parent.mkdir()
    _materialise(clean_root, {**files, "settings/base.json": _base_url("two")})
    clean = _StatefulIngestor()
    GraphUpdater(
        ingestor=clean,
        repo_path=clean_root,
        parsers=parsers,
        queries=queries,
        project_name="proj",
        exclude_paths=excludes,
    ).run(force=True)
    assert _snapshot(store) == _snapshot(clean)


def test_cached_jsonc_reader_handles_crlf_and_cr_comments(tmp_path: Path) -> None:
    cfg = tmp_path / "tsconfig.json"
    cfg.write_bytes(
        b'{\r\n  // line comment\r\n  "compilerOptions": {\r    // lone CR\r    "baseUrl": "src"\r\n  }\r\n}\r\n'
    )
    reads: dict[Path, tuple[dict | None, str]] = {}
    parsed = ip._load_jsonc(cfg, reads)
    assert parsed == {"compilerOptions": {"baseUrl": "src"}}
    assert reads[cfg][1] != ""
