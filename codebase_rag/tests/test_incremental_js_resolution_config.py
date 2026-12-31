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
import stat
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

import pytest

from codebase_rag import constants as cs
from codebase_rag import js_ts_engine
from codebase_rag.checkout_state import state_file
from codebase_rag.graph_updater import GraphUpdater, _hash_file
from codebase_rag.parser_loader import load_parsers
from codebase_rag.parsers import import_processor as ip
from codebase_rag.parsers.js_configs import TsconfigIndex, load_tsconfig_index
from codebase_rag.parsers.js_ts.module_paths import JsWorkspace
from codebase_rag.tests.conftest import entry_denied, needs_binding_permissions
from codebase_rag.tests.engine_modes import not_compared
from codebase_rag.tests.test_incremental_deleted_dependents import (
    Snapshot,
    _materialise,
    _snapshot,
)
from codebase_rag.tests.test_ts_tsconfig_paths import _TO_THE_FILESYSTEM_ROOT, _link
from codebase_rag.types_defs import JsonValue
from evals.cgr_graph import _StatefulIngestor

# For a test that watches or fails Python's own readers of the configs, which
# the Rust engine, whose reads of them are its own, never calls.
_ON_PYTHON = pytest.mark.index_engine("javascript=python,typescript=python,tsx=python")


class _ConfigChange(NamedTuple):
    # Files that stay as they are, and the one config file that changes;
    # None for a file that is not there on that side of the change. `links`
    # are made on both sides, each path naming its target.
    files: dict[str, str]
    path: str
    before: str | None
    after: str | None
    links: tuple[tuple[str, str], ...] = ()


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
    "vite-alias-edited": _ConfigChange(
        {
            "site/App.vue": '<script setup>import Tile from "@/Card"</script><template><Tile/></template>',
            "site/one/Card.vue": "<template>one</template>",
            "site/two/Card.vue": "<template>two</template>",
        },
        "site/vite.config.ts",
        "export default { resolve: { alias: { '@': path.resolve(__dirname, './one') } } }",
        "export default { resolve: { alias: { '@': path.resolve(__dirname, './two') } } }",
    ),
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
    "deep-tsconfig-edited": _ConfigChange(
        {f"examples/deep/app/{name}": text for name, text in _ALIASED.items()},
        "examples/deep/app/tsconfig.json",
        _alias_to("one"),
        _alias_to("two"),
    ),
    "package-base-added": _ConfigChange(
        {
            **_ALIASED,
            "tsconfig.json": _json({"extends": "@org/settings"}),
            "config/package.json": _json(
                {"name": "@org/settings", "tsconfig": "paths.json"}
            ),
        },
        "config/paths.json",
        None,
        _json({"compilerOptions": {"paths": {"@lib/*": ["../src/two/*"]}}}),
    ),
    "extended-base-url-edited": _ConfigChange(
        _EXTENDED, "configs/base.json", _base_url("one"), _base_url("two")
    ),
    # The base is created beside an entry naming the filesystem root, which
    # raised while the rules were read (#3983 review).
    "extended-base-created-beside-an-entry-out-of-the-repository": _ConfigChange(
        {
            **_EXTENDED,
            "tsconfig.json": _json(
                {"extends": ["./configs/base", _TO_THE_FILESYSTEM_ROOT]}
            ),
        },
        "configs/base.json",
        None,
        _base_url("one"),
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


class _Synced(NamedTuple):
    # The graph the first index wrote, the one the sync left, and a fresh
    # index's of the changed tree.
    before: Snapshot
    synced: Snapshot
    fresh: Snapshot


def _sync_and_index_fresh(
    temp_repo: Path, change: _ConfigChange, updater_kind: str, mode: str
) -> _Synced:
    root = temp_repo / "proj"
    _materialise(root, _with(change, change.before))
    _link(root, dict(change.links))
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
    _link(clean_root, dict(change.links))
    clean = _StatefulIngestor()
    _updater(clean, clean_root).run(force=True)
    return _Synced(before, _snapshot(store), _snapshot(clean))


@pytest.mark.parametrize(
    ("updater_kind", "mode"), _MODES, ids=[f"{u}-{m}" for u, m in _MODES]
)
@pytest.mark.parametrize("change", list(_CHANGES.values()), ids=list(_CHANGES))
def test_a_sync_after_a_resolution_config_change_matches_a_fresh_index(
    temp_repo: Path, change: _ConfigChange, updater_kind: str, mode: str
) -> None:
    before, synced, fresh = _sync_and_index_fresh(temp_repo, change, updater_kind, mode)
    # Each change must move an edge, or the comparison holds trivially.
    assert before != fresh
    assert synced == fresh, sorted(synced[1] ^ fresh[1])


def _shared_from(base_url: str) -> str:
    return _json({"compilerOptions": {"baseUrl": base_url}})


# `y/tsconfig.json` links to `templates/app.json`, which sets its `baseUrl`.
_LINKED_IN = {
    "y/src/one/shared.ts": _helper(1),
    "y/src/two/shared.ts": _helper(2),
    "y/app.ts": _EXTENDED["src/app.ts"],
}
_LINK_IN = (("y/tsconfig.json", "../templates/app.json"),)


# Configs reached through links. One file, linked in as `x/tsconfig.json` and
# `y/tsconfig.json`, extends `./base.json`, which names `x/base.json` from one
# and `y/base.json` from the other. A config linked in, and a base reached
# through a folder link, are edited where they resolve to, the path the walk
# and a re-ingest give them.
_LINKED_CHANGES = {
    "base-of-a-config-linked-into-two-folders": _ConfigChange(
        {
            "templates/app.json": _json({"extends": "./base.json"}),
            "x/base.json": _shared_from("src"),
            "y/src/one/shared.ts": _helper(1),
            "y/src/two/shared.ts": _helper(2),
            "y/app.ts": _EXTENDED["src/app.ts"],
        },
        "y/base.json",
        _shared_from("src/one"),
        _shared_from("src/two"),
        (
            ("x/tsconfig.json", "../templates/app.json"),
            ("y/tsconfig.json", "../templates/app.json"),
        ),
    ),
    "config-linked-in-from-another-folder": _ConfigChange(
        _LINKED_IN,
        "templates/app.json",
        _shared_from("src/one"),
        _shared_from("src/two"),
        _LINK_IN,
    ),
    # The file the link names is deleted, or created where the link named
    # nothing, so the rules are read while it dangles, before the change for
    # a new updater and after it for a held one, and the search passed the
    # link by (#3983 review).
    "file-a-config-link-names-deleted": _ConfigChange(
        _LINKED_IN, "templates/app.json", _shared_from("src/one"), None, _LINK_IN
    ),
    "file-a-config-link-names-created": _ConfigChange(
        _LINKED_IN, "templates/app.json", None, _shared_from("src/one"), _LINK_IN
    ),
    "base-reached-through-a-folder-link": _ConfigChange(
        {
            **{rel: text for rel, text in _EXTENDED.items() if rel != "tsconfig.json"},
            "tsconfig.json": _json({"extends": "./configs/link/base.json"}),
        },
        "configs/real/base.json",
        _shared_from("../../src/one"),
        _shared_from("../../src/two"),
        (("configs/link", "real"),),
    ),
    # `q/d` links to `p/d`, so `q/d/a.json` is `p/d/a.json` met again below
    # itself, but its `./b.json` names `../config.json` from `q/d/`: the
    # base that sets `baseUrl`. Ended as a cycle, the walk never read it.
    "base-named-from-a-config-met-again-through-a-folder-link": _ConfigChange(
        {
            "q/src/one/shared.ts": _helper(1),
            "q/src/two/shared.ts": _helper(2),
            "src/app.ts": _EXTENDED["src/app.ts"],
            "tsconfig.json": _json({"extends": "./p/d/a.json"}),
            "p/d/a.json": _json({"extends": "./b.json"}),
            "p/d/b.json": _json({"extends": ["../config.json", "../../q/d/a.json"]}),
            "p/config.json": _json({}),
        },
        "q/config.json",
        _shared_from("src/one"),
        _shared_from("src/two"),
        (("q/d", "../p/d"),),
    ),
}


@pytest.mark.skipif(os.name == "nt", reason="links need privileges on Windows")
@pytest.mark.parametrize(
    ("updater_kind", "mode"), _MODES, ids=[f"{u}-{m}" for u, m in _MODES]
)
@pytest.mark.parametrize(
    "change", list(_LINKED_CHANGES.values()), ids=list(_LINKED_CHANGES)
)
def test_a_sync_after_a_change_to_a_config_reached_through_a_link_matches_a_fresh_index(
    temp_repo: Path, change: _ConfigChange, updater_kind: str, mode: str
) -> None:
    # A change to either base went unseen, so the importers it governs kept
    # their old targets (#3983 review).
    before, synced, fresh = _sync_and_index_fresh(temp_repo, change, updater_kind, mode)
    assert before != fresh
    assert synced == fresh, sorted(synced[1] ^ fresh[1])


# `Core.ts`'s `Util.Helper` interface and `Core/Util.ts`'s `Helper` function
# are both `proj.Core.Util.Helper`, and a fresh index gives each that name.
# A config edit re-parses both, as waiters only, so the pair is found among
# the files re-parsed rather than from an edited one.
_SHARED_NAME = _ConfigChange(
    {
        "Core.ts": "export namespace Util {\n  export interface Helper {}\n}\n",
        "Core/Util.ts": "export function Helper(): number {\n  return 1\n}\n",
    },
    "tsconfig.json",
    _alias_to("one"),
    _alias_to("two"),
)
# A held updater's forced rebuild is no sync: it keeps the last run's
# definitions in its registry whatever changed, config or not, and so names
# this interface `@line` with no config edit at all.
_SYNC_MODES = [(kind, mode) for kind, mode in _MODES if mode != "rebuild"]


@pytest.mark.parametrize(
    ("updater_kind", "mode"),
    _SYNC_MODES,
    ids=[f"{u}-{m}" for u, m in _SYNC_MODES],
)
def test_a_config_sync_names_modules_sharing_a_name_as_a_fresh_index_does(
    temp_repo: Path, updater_kind: str, mode: str
) -> None:
    _before, synced, fresh = _sync_and_index_fresh(
        temp_repo, _SHARED_NAME, updater_kind, mode
    )
    assert (cs.NodeLabel.INTERFACE.value, "proj.Core.Util.Helper") in fresh[0]
    assert synced == fresh, (sorted(synced[0] ^ fresh[0]), sorted(synced[1] ^ fresh[1]))


@pytest.mark.parametrize("base_exists", [True, False])
def test_reingest_follows_inherited_aliases_in_their_own_package(
    temp_repo: Path, base_exists: bool
) -> None:
    root = temp_repo / "proj"
    base = "packages/web/base.json"
    files = {
        f"packages/{package}/{name}": text
        for package in ("api", "web")
        for name, text in _ALIASED.items()
    }
    files["packages/api/tsconfig.json"] = _alias_to("one")
    files["packages/web/tsconfig.json"] = _json({"extends": "./base"})
    if base_exists:
        files[base] = _alias_to("one")
    _materialise(root, files)
    store = _StatefulIngestor()
    held = _updater(store, root)
    held.run(force=True)

    def calls() -> set[tuple[str, str]]:
        return {
            (caller, target)
            for _, caller, rel, _, target in _snapshot(store)[1]
            if rel == "CALLS"
        }

    api = ("proj.packages.api.src.app.main", "proj.packages.api.src.one.shared.helper")
    web = "proj.packages.web.src.app.main"
    expected = {api}
    if base_exists:
        expected.add((web, "proj.packages.web.src.one.shared.helper"))
    assert calls() == expected

    _write_after_cache(root, base, _alias_to("two"))
    _sync(lambda: held, "reingest", base, deleted=False)
    assert calls() == {api, (web, "proj.packages.web.src.two.shared.helper")}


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
    read_configs = ip.load_tsconfig_index
    discover_workspace = ip.discover_js_workspace
    orig_tsconfig_rules = ip.ImportProcessor.tsconfig_rules.fget
    orig_workspace_packages = ip.ImportProcessor.js_workspace_packages.fget
    assert orig_tsconfig_rules is not None
    assert orig_workspace_packages is not None

    def counted_read(repo_path: Path) -> TsconfigIndex:
        if reads.target is None or (active and active[-1] is reads.target):
            reads.tsconfig_searches.append(repo_path)
        return read_configs(repo_path)

    def counted_discover(repo_path: Path) -> JsWorkspace:
        if reads.target is None or (active and active[-1] is reads.target):
            reads.workspace_walks.append(repo_path)
        return discover_workspace(repo_path)

    def wrapped_tsconfig_rules(self: ip.ImportProcessor) -> TsconfigIndex:
        active.append(self)
        try:
            return orig_tsconfig_rules(self)
        finally:
            active.pop()

    def wrapped_workspace_packages(self: ip.ImportProcessor) -> list[tuple[str, Path]]:
        active.append(self)
        try:
            return orig_workspace_packages(self)
        finally:
            active.pop()

    monkeypatch.setattr(ip, "load_tsconfig_index", counted_read)
    monkeypatch.setattr(ip, "discover_js_workspace", counted_discover)
    monkeypatch.setattr(
        ip.ImportProcessor, "tsconfig_rules", property(wrapped_tsconfig_rules)
    )
    monkeypatch.setattr(
        ip.ImportProcessor,
        "js_workspace_packages",
        property(wrapped_workspace_packages),
    )
    return reads


# Edits no resolution rule is read from: a source file nothing imports, a
# JSON file no config names, and a deeply nested config outside the search.
_UNRELATED_EDITS = {
    "source": ("src/two/shared.ts", _helper(3)),
    "data-json": ("fixtures/data.json", _json({"value": 2})),
    "deep-tsconfig": ("examples/deep/app/tsconfig.unused.json", _alias_to("two")),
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
            "examples/deep/app/tsconfig.unused.json": _alias_to("one"),
        },
    )
    updater = _updater(_StatefulIngestor(), root)
    if counted_reads is not None:
        counted_reads.track(updater.factory.import_processor)
    updater.run(force=True)
    return root, updater


def _reparsed_by(
    updater: GraphUpdater, root: Path, edit: tuple[str, str], mode: str
) -> set[str]:
    """The files a sync of one edit parses again, as a run or a re-ingest."""
    rel, text = edit
    _write_after_cache(root, rel, text)
    if mode == "run":
        updater.run(force=False)
        return set(updater._reparsed_file_keys)
    report = updater.reingest([rel])
    return {*report.reparsed, *report.affected}


@_ON_PYTHON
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

    reparsed = _reparsed_by(updater, root, edit, mode)

    assert counted_reads.tsconfig_searches == []
    assert counted_reads.workspace_walks == []
    assert reparsed == {edit[0]}


@pytest.mark.parametrize("mode", ["run", "reingest"])
@pytest.mark.parametrize(
    "edit", list(_UNRELATED_EDITS.values()), ids=list(_UNRELATED_EDITS)
)
def test_a_sync_with_no_config_change_reparses_no_extra_file(
    temp_repo: Path, edit: tuple[str, str], mode: str
) -> None:
    # The engine's half of the test above: what it reads, no wrapper sees.
    root, updater = _indexed_project(temp_repo)

    assert _reparsed_by(updater, root, edit, mode) == {edit[0]}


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


def test_classifying_edits_reads_the_configs_once(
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

    read_configs = ip.load_tsconfig_index
    reads: list[Path] = []

    def counted(repo_path: Path) -> TsconfigIndex:
        reads.append(repo_path)
        return read_configs(repo_path)

    monkeypatch.setattr(ip, "load_tsconfig_index", counted)
    import_processor = updater.factory.import_processor

    # A config is known by its name, without a read of what any says.
    assert import_processor.reads_js_resolution_config("tsconfig.json")
    assert reads == []
    assert not import_processor.reads_js_resolution_config("main.py")
    assert import_processor.reads_js_resolution_config("configs/base.json")
    assert reads == [root]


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
    index = load_tsconfig_index(tmp_path)
    assert index.governing[""].base_url == "src/"
    assert index.observed_digests == {"tsconfig.json": _hash_file(cfg)}


def _fresh_snapshot(temp_repo: Path, files: dict[str, str]) -> Snapshot:
    clean_root = temp_repo / "clean" / "proj"
    clean_root.parent.mkdir()
    _materialise(clean_root, files)
    clean = _StatefulIngestor()
    _updater(clean, clean_root).run(force=True)
    return _snapshot(clean)


def _unreadable(
    original: Callable[..., bytes | str], target: Path
) -> Callable[..., bytes | str]:
    # `original`, a reader of `Path`, raising for the file at `target` alone,
    # as a file there but unreadable for a moment does without root's
    # privilege to strip.
    target_identity = os.path.realpath(target)

    def reader(self: Path, *args: str, **kwargs: str) -> bytes | str:
        if os.path.realpath(self) == target_identity:
            raise PermissionError(f"{target.name} is unreadable for now")
        return original(self, *args, **kwargs)

    return reader


def _unreadable_checkout(target: Path) -> Callable[..., bytes]:
    # Wraps `graph_updater.read_checkout_bytes`, raising for `target` alone.
    from codebase_rag import graph_updater as gu

    real_read = gu.read_checkout_bytes
    target_identity = os.path.realpath(target)

    def reader(
        read_root: Path,
        path: Path | str,
        *,
        allow_in_root_symlinks: bool = False,
        max_bytes: int | None = None,
    ) -> bytes:
        candidate = Path(path)
        full = candidate if candidate.is_absolute() else read_root / candidate
        if os.path.realpath(full) == target_identity:
            raise PermissionError(f"{target.name} is unreadable for now")
        return real_read(
            read_root,
            path,
            allow_in_root_symlinks=allow_in_root_symlinks,
            max_bytes=max_bytes,
        )

    return reader


def _unreadable_for_the_engine(patch: pytest.MonkeyPatch, target: Path) -> None:
    # The same for what Rust reads, which no patch of `Path` reaches, the rules
    # and the engine's sources: the file loses its permissions meanwhile. Root
    # reads it all the same, as Windows does, and there the sync has nothing to
    # recover from. Each engine misses reads of its own, so that sync is
    # `not_compared`.
    readable = stat.S_IMODE(target.stat().st_mode)

    def without[**P, R](read: Callable[P, R]) -> Callable[P, R]:
        def reading(*args: P.args, **kwargs: P.kwargs) -> R:
            target.chmod(0)
            try:
                return read(*args, **kwargs)
            finally:
                target.chmod(readable)

        return reading

    for name in ("js_ts_read_ahead", "js_ts_index"):
        patch.setattr(js_ts_engine, name, without(getattr(js_ts_engine, name)))
    patch.setattr(ip, "load_tsconfig_index", without(ip.load_tsconfig_index))


@pytest.mark.parametrize("updater_kind", ["held", "fresh"])
def test_a_config_reingest_leaves_a_waiter_it_cannot_read_for_the_next_sync(
    temp_repo: Path, monkeypatch: pytest.MonkeyPatch, updater_kind: str
) -> None:
    # A config edit makes every JS/TS module a waiter. One there but
    # unreadable aborted the whole re-ingest in the flow planning; it is left
    # as it was and read by the next sync, and the edit applies (#3983
    # review).
    from codebase_rag import graph_updater as gu

    root = temp_repo / "proj"
    files = {**_ALIASED, "src/other.ts": _run(1)}
    _materialise(root, {**files, "tsconfig.json": _alias_to("one")})
    store = _StatefulIngestor()
    held = _updater(store, root)
    held.run(force=True)
    _write_after_cache(root, "tsconfig.json", _alias_to("two"))
    updater = held if updater_kind == "held" else _updater(store, root)

    with monkeypatch.context() as patch:
        patch.setattr(
            gu, "read_checkout_bytes", _unreadable_checkout(root / "src/other.ts")
        )
        report = updater.reingest(["tsconfig.json"])

    assert "src/other.ts" not in report.affected
    assert "src/app.ts" in report.affected
    fresh = _fresh_snapshot(temp_repo, {**files, "tsconfig.json": _alias_to("two")})
    assert _snapshot(store) == fresh
    updater.run(force=False)
    assert "src/other.ts" in updater._reparsed_file_keys
    assert _snapshot(store) == fresh


@pytest.mark.parametrize(
    ("updater_kind", "mode"), _MODES, ids=[f"{u}-{m}" for u, m in _MODES]
)
def test_a_config_unreadable_while_the_rules_are_read_is_read_by_the_next_sync(
    temp_repo: Path, monkeypatch: pytest.MonkeyPatch, updater_kind: str, mode: str
) -> None:
    # Editing `web/tsconfig.json` reads every config again. The root one,
    # unchanged but unreadable for that moment, set no aliases, so `app.ts`
    # lost its import under a hash that called it current, and the rules
    # without it stayed in a held updater. Its read failing marks it for the
    # next sync, which reads the rules again (#3983 review).
    root = temp_repo / "proj"
    files = {**_ALIASED, "tsconfig.json": _alias_to("one")}
    _materialise(root, {**files, "web/tsconfig.json": _json({})})
    store = _StatefulIngestor()
    held = _updater(store, root)
    held.run(force=True)
    web = _json({"compilerOptions": {"baseUrl": "."}})
    _write_after_cache(root, "web/tsconfig.json", web)
    updater = held if updater_kind == "held" else _updater(store, root)

    with monkeypatch.context() as patch, not_compared():
        _unreadable_for_the_engine(patch, root / "tsconfig.json")
        _sync(lambda: updater, mode, "web/tsconfig.json", deleted=False)

    updater.run(force=False)
    fresh = _fresh_snapshot(temp_repo, {**files, "web/tsconfig.json": web})
    assert _snapshot(store) == fresh, sorted(_snapshot(store)[1] ^ fresh[1])


@pytest.mark.skipif(os.name == "nt", reason="links need privileges on Windows")
def test_an_extends_walk_stops_at_its_budget_and_every_json_file_counts(
    temp_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Each config names the next through both `a` and `b`, which link to
    # `.`: no file repeats on the way down, yet the spellings double at each
    # level. The walk stops at its budget, keeps what it read, and, the rest
    # of the chain unknown, takes any JSON file for a config (#3983 review).
    budget = 100
    monkeypatch.setattr(cs, "TSCONFIG_EXTENDS_VISIT_BUDGET", budget)
    depth = 12
    root = temp_repo / "proj"
    configs: dict[str, str] = {
        f"c{level}.json": _json(
            {"extends": [f"./a/c{level + 1}.json", f"./b/c{level + 1}.json"]}
        )
        for level in range(depth)
    }
    configs["c0.json"] = _json(
        {
            "compilerOptions": {"baseUrl": "src"},
            "extends": ["./a/c1.json", "./b/c1.json"],
        }
    )
    _materialise(
        root,
        {
            **configs,
            f"c{depth}.json": _json({}),
            "tsconfig.json": _json({"extends": "./c0.json"}),
        },
    )
    _link(root, {"a": ".", "b": "."})

    index = load_tsconfig_index(root)

    assert index.extended.cut
    # Each config read names two spellings of each of its two bases, and the
    # files they resolve to.
    assert len(index.extended.keys) <= 8 * (budget + 1)
    assert index.governing[""].base_url == "src/"
    import_processor = _updater(_StatefulIngestor(), root).factory.import_processor
    assert import_processor.reads_js_resolution_config(f"c{depth}.json")
    assert not import_processor.reads_js_resolution_config("src/app.ts")


@pytest.mark.parametrize(
    ("updater_kind", "mode"), _MODES, ids=[f"{u}-{m}" for u, m in _MODES]
)
def test_a_base_outside_the_walk_unreadable_while_the_rules_are_read_is_retried(
    temp_repo: Path, monkeypatch: pytest.MonkeyPatch, updater_kind: str, mode: str
) -> None:
    # The base the root config extends sits under `node_modules`, which the
    # walk never hashes, so marking it for retry marked nothing, and the next
    # sync found the graph in sync with `app.ts` short of its import. The
    # found config whose chain reached it is marked instead (#3983 review).
    root = temp_repo / "proj"
    base = "node_modules/shared/base.json"
    files = {
        **{rel: text for rel, text in _EXTENDED.items() if rel != "tsconfig.json"},
        "tsconfig.json": _json({"extends": f"./{base}"}),
        base: _json({"compilerOptions": {"baseUrl": "../../src/one"}}),
    }
    _materialise(root, {**files, "web/tsconfig.json": _json({})})
    store = _StatefulIngestor()
    held = _updater(store, root)
    held.run(force=True)
    web = _json({"compilerOptions": {"baseUrl": "."}})
    _write_after_cache(root, "web/tsconfig.json", web)
    updater = held if updater_kind == "held" else _updater(store, root)

    with monkeypatch.context() as patch, not_compared():
        _unreadable_for_the_engine(patch, root / base)
        _sync(lambda: updater, mode, "web/tsconfig.json", deleted=False)

    updater.run(force=False)
    fresh = _fresh_snapshot(temp_repo, {**files, "web/tsconfig.json": web})
    assert _snapshot(store) == fresh, sorted(_snapshot(store)[1] ^ fresh[1])


# `a.ts` calls the closure `b.ts`'s `make` returns, so the flow planning of a
# re-parse of `a.ts` reads `b.ts` for the closure's facts.
_CLOSURE_FACTORY = {
    "src/b.ts": (
        "export function make(): (fn: () => number) => number {\n"
        "  return (fn) => fn()\n}\n"
    ),
    "src/a.ts": (
        "import { make } from './b'\n\n"
        "export function cb(): number {\n  return 1\n}\n\n"
        "export function go(): number {\n  const f = make()\n  return f(cb)\n}\n"
    ),
}


@pytest.mark.parametrize(
    ("updater_kind", "mode"), _SYNC_MODES, ids=[f"{u}-{m}" for u, m in _SYNC_MODES]
)
def test_a_config_sync_leaves_a_flow_input_it_cannot_read_for_the_next_sync(
    temp_repo: Path, monkeypatch: pytest.MonkeyPatch, updater_kind: str, mode: str
) -> None:
    # A config edit changes no flow input, yet the planning of the waiters'
    # re-parse read `b.ts` for the closure `a.ts` calls, and one unreadable
    # for that moment aborted the whole sync. It is left for the next sync,
    # marked, as an unreadable waiter is (#3983 review).
    root = temp_repo / "proj"
    files = {**_ALIASED, **_CLOSURE_FACTORY}
    _materialise(root, {**files, "tsconfig.json": _alias_to("one")})
    store = _StatefulIngestor()
    held = _updater(store, root)
    held.run(force=True)
    _write_after_cache(root, "tsconfig.json", _alias_to("two"))
    updater = held if updater_kind == "held" else _updater(store, root)

    from codebase_rag import graph_updater as gu

    with monkeypatch.context() as patch:
        patch.setattr(
            gu, "read_checkout_bytes", _unreadable_checkout(root / "src/b.ts")
        )
        _sync(lambda: updater, mode, "tsconfig.json", deleted=False)

    updater.run(force=False)
    fresh = _fresh_snapshot(temp_repo, {**files, "tsconfig.json": _alias_to("two")})
    assert _snapshot(store) == fresh, sorted(_snapshot(store)[1] ^ fresh[1])


@pytest.mark.parametrize("updater_kind", ["held", "fresh"])
def test_a_config_reingest_marks_a_waiter_gone_while_it_plans(
    temp_repo: Path, monkeypatch: pytest.MonkeyPatch, updater_kind: str
) -> None:
    # `other.ts` goes between the graph naming it a waiter and its read, and
    # comes back unchanged before the next sync, whose hash check then took
    # it for current, links from the old rules and all (#3983 review).
    root = temp_repo / "proj"
    other = root / "src/other.ts"
    files = {**_ALIASED, "src/other.ts": _ALIASED["src/app.ts"]}
    _materialise(root, {**files, "tsconfig.json": _alias_to("one")})
    store = _StatefulIngestor()
    held = _updater(store, root)
    held.run(force=True)
    _write_after_cache(root, "tsconfig.json", _alias_to("two"))
    updater = held if updater_kind == "held" else _updater(store, root)
    from codebase_rag import graph_updater as gu

    read_bytes = gu.read_checkout_bytes

    def gone_once_read(
        read_root: Path,
        path: Path | str,
        *,
        allow_in_root_symlinks: bool = False,
        max_bytes: int | None = None,
    ) -> bytes:
        candidate = Path(path)
        full = candidate if candidate.is_absolute() else read_root / candidate
        if os.path.realpath(full) == os.path.realpath(other) and other.exists():
            other.unlink()
            raise FileNotFoundError(f"{other.name} is gone for now")
        return read_bytes(
            read_root,
            path,
            allow_in_root_symlinks=allow_in_root_symlinks,
            max_bytes=max_bytes,
        )

    with monkeypatch.context() as patch:
        patch.setattr(gu, "read_checkout_bytes", gone_once_read)
        report = updater.reingest(["tsconfig.json"])
    other.write_text(files["src/other.ts"], encoding="utf-8")

    assert "src/other.ts" not in report.affected
    updater.run(force=False)
    fresh = _fresh_snapshot(temp_repo, {**files, "tsconfig.json": _alias_to("two")})
    assert _snapshot(store) == fresh, sorted(_snapshot(store)[1] ^ fresh[1])


_WORKSPACE_PAIR = {
    **_WORKSPACE,
    "packages/a/package.json": _json({"name": "@acme/a"}),
    "packages/b/src/index.ts": _run(2),
}


@pytest.mark.parametrize(
    ("updater_kind", "mode"), _MODES, ids=[f"{u}-{m}" for u, m in _MODES]
)
def test_a_package_json_unreadable_while_the_rules_are_read_is_read_by_the_next_sync(
    temp_repo: Path, monkeypatch: pytest.MonkeyPatch, updater_kind: str, mode: str
) -> None:
    # Renaming package `b` reads every package.json again. Package `a`'s,
    # unchanged but unreadable for that moment, read as no package, so
    # `main.ts` lost its import of `@acme/a` under a hash that called it
    # current, and a held updater kept the map without it (#3983 review).
    root = temp_repo / "proj"
    files = dict(_WORKSPACE_PAIR)
    _materialise(root, {**files, "packages/b/package.json": _json({"name": "@acme/b"})})
    store = _StatefulIngestor()
    held = _updater(store, root)
    held.run(force=True)
    renamed = _json({"name": "@acme/renamed"})
    _write_after_cache(root, "packages/b/package.json", renamed)
    updater = held if updater_kind == "held" else _updater(store, root)

    with monkeypatch.context() as patch, not_compared():
        patch.setattr(
            Path,
            "read_text",
            _unreadable(Path.read_text, root / "packages/a/package.json"),
        )
        _unreadable_for_the_engine(patch, root / "packages/a/package.json")
        _sync(lambda: updater, mode, "packages/b/package.json", deleted=False)

    updater.run(force=False)
    fresh = _fresh_snapshot(temp_repo, {**files, "packages/b/package.json": renamed})
    assert _snapshot(store) == fresh, sorted(_snapshot(store)[1] ^ fresh[1])


def _unreadable_once_listed(patch: pytest.MonkeyPatch, manifest: Path) -> None:
    # Reads of `manifest` fail from the moment the workspace walk has read
    # it: its name was read, and a read of its `exports` would come after.
    identity = os.path.realpath(manifest)
    discover = ip.discover_js_workspace
    listed: list[Path] = []
    read_text = Path.read_text

    def discovered(repo_path: Path) -> JsWorkspace:
        workspace = discover(repo_path)
        listed.append(repo_path)
        return workspace

    def reader(self: Path, *args: str, **kwargs: str) -> str:
        if listed and os.path.realpath(self) == identity:
            raise PermissionError(f"{manifest.name} is unreadable for now")
        return read_text(self, *args, **kwargs)

    patch.setattr(ip, "discover_js_workspace", discovered)
    patch.setattr(Path, "read_text", reader)


# Package `a` names `src/one.ts` for its root in `exports`, beside the
# conventional `src/index.ts` a manifest silent about it falls back to.
_EXPORTING_PAIR = {
    **_EXPORTING,
    "packages/a/src/index.ts": _run(0),
    "packages/a/package.json": _exports("one"),
    "packages/b/src/index.ts": _run(2),
}


@_ON_PYTHON
@pytest.mark.parametrize(
    ("updater_kind", "mode"), _MODES, ids=[f"{u}-{m}" for u, m in _MODES]
)
def test_a_package_json_read_for_its_name_is_not_read_again_for_its_exports(
    temp_repo: Path, monkeypatch: pytest.MonkeyPatch, updater_kind: str, mode: str
) -> None:
    # Renaming package `b` reads every package.json again. Package `a`'s was
    # read for its name and then again for its `exports`, and the second
    # read failing for a moment read as a manifest declaring none: `main.ts`
    # took the conventional `src/index.ts` under a hash that called it
    # current, with nothing marked for the next sync. The one read serves
    # both (#3985 review).
    root = temp_repo / "proj"
    files = dict(_EXPORTING_PAIR)
    _materialise(root, {**files, "packages/b/package.json": _json({"name": "@acme/b"})})
    store = _StatefulIngestor()
    held = _updater(store, root)
    held.run(force=True)
    renamed = _json({"name": "@acme/renamed"})
    _write_after_cache(root, "packages/b/package.json", renamed)
    updater = held if updater_kind == "held" else _updater(store, root)

    with monkeypatch.context() as patch:
        _unreadable_once_listed(patch, root / "packages/a/package.json")
        _sync(lambda: updater, mode, "packages/b/package.json", deleted=False)

    updater.run(force=False)
    fresh = _fresh_snapshot(temp_repo, {**files, "packages/b/package.json": renamed})
    assert _snapshot(store) == fresh, sorted(_snapshot(store)[1] ^ fresh[1])


@needs_binding_permissions
def test_unreadable_extends_directory_marks_extending_config_for_retry(
    temp_repo: Path,
) -> None:
    # Greptile P1, PR #3983: if probing an `extends` target fails with EACCES
    # (e.g. a temporarily unreadable folder under `node_modules`), the reading
    # must mark the extending config unread so the next sync retries once
    # access returns.
    root = temp_repo / "proj"
    base_rel = "node_modules/shared/base.json"
    _materialise(
        root,
        {
            base_rel: _json({"compilerOptions": {"baseUrl": "src"}}),
            "tsconfig.json": _json({"extends": f"./{base_rel}"}),
        },
    )
    with entry_denied((root / base_rel).parent):
        index = load_tsconfig_index(root)

    assert "tsconfig.json" in index.unread
    assert index.governing[""].base_url is None

    recovered = load_tsconfig_index(root)
    assert "tsconfig.json" not in recovered.unread
    assert recovered.governing[""].base_url == "node_modules/shared/src/"


def test_shared_extends_chain_caches_reads_and_bounds_total_visits(
    temp_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Greptile P1/P2, PR #3983: many sibling configs sharing one deep `extends`
    # chain must reuse the cached base subchain without re-charging the visit
    # budget: the chain's ten and one for each sibling fit it, ten for each of
    # them would not.
    root = temp_repo / "proj"
    depth = 10
    files: dict[str, str] = {
        f"shared/c{i}.json": _json({"extends": f"./c{i + 1}.json"})
        for i in range(depth - 1)
    }
    files[f"shared/c{depth - 1}.json"] = _json(
        {"compilerOptions": {"baseUrl": "src", "customConditions": ["shared"]}}
    )
    siblings = 12
    for idx in range(siblings):
        files[f"pkg{idx}/tsconfig.json"] = _json({"extends": "../shared/c0.json"})
    _materialise(root, files)

    monkeypatch.setattr(cs, "TSCONFIG_EXTENDS_VISIT_BUDGET", 40)

    index = load_tsconfig_index(root)

    assert not index.extended.cut
    for idx in range(siblings):
        assert index.governing[f"pkg{idx}/"].base_url == "shared/src/"
        assert index.governing[f"pkg{idx}/"].custom_conditions == frozenset({"shared"})


def test_exhausted_extends_budget_keeps_later_configs_own_settings(
    temp_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Greptile P1, PR #3983: even when an earlier config's `extends` walk
    # exhausts `TSCONFIG_EXTENDS_VISIT_BUDGET`, later configs must still read
    # and keep settings written directly in their own files.
    root = temp_repo / "proj"
    depth = 12
    files: dict[str, str] = {
        f"deep/b{i}.json": _json({"extends": f"./b{i + 1}.json"})
        for i in range(depth - 1)
    }
    files[f"deep/b{depth - 1}.json"] = _json({"compilerOptions": {"baseUrl": "far"}})
    files["aaa/tsconfig.json"] = _json({"extends": "../deep/b0.json"})
    files["zzy/base.json"] = _json({"compilerOptions": {"baseUrl": "ignored"}})
    files["zzy/tsconfig.json"] = _json(
        {
            "extends": "./base.json",
            "compilerOptions": {"baseUrl": "own", "customConditions": ["own-cond"]},
        }
    )
    files["zzz/tsconfig.json"] = _json(
        {"compilerOptions": {"baseUrl": "src", "customConditions": ["local"]}}
    )
    _materialise(root, files)

    monkeypatch.setattr(cs, "TSCONFIG_EXTENDS_VISIT_BUDGET", 5)

    index = load_tsconfig_index(root)

    assert index.extended.cut
    assert index.governing["zzz/"].base_url == "zzz/src/"
    assert index.governing["zzz/"].custom_conditions == frozenset({"local"})
    assert index.governing["zzy/"].base_url == "zzy/own/"
    assert index.governing["zzy/"].custom_conditions == frozenset({"own-cond"})


def test_cached_extends_summaries_respect_visit_budget(
    temp_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Greptile P2 Security, PR #3983: many siblings listing many cached chain
    # heads must not bypass `TSCONFIG_EXTENDS_VISIT_BUDGET` via cached summary
    # hits, while later configs still retain settings declared directly in
    # their own files.
    root = temp_repo / "proj"
    chains = 4
    chain_len = 5
    files: dict[str, str] = {}
    heads: list[str] = []
    for c in range(chains):
        heads.append(f"../chains/c{c}_0.json")
        for step in range(chain_len - 1):
            files[f"chains/c{c}_{step}.json"] = _json(
                {"extends": f"./c{c}_{step + 1}.json"}
            )
        files[f"chains/c{c}_{chain_len - 1}.json"] = _json(
            {"compilerOptions": {"baseUrl": f"src{c}"}}
        )
    for idx in range(20):
        files[f"pkg{idx:02d}/tsconfig.json"] = _json({"extends": heads})
    files["zzz/tsconfig.json"] = _json(
        {
            "extends": heads,
            "compilerOptions": {"baseUrl": "own", "customConditions": ["direct"]},
        }
    )
    _materialise(root, files)

    budget = 30
    monkeypatch.setattr(cs, "TSCONFIG_EXTENDS_VISIT_BUDGET", budget)

    index = load_tsconfig_index(root)

    assert index.extended.cut
    governing = index.governing
    # The first configs' four heads, each a visit, are read before the budget
    # is out, and the last ones' are not.
    assert governing["pkg19/"].base_url is None
    assert governing["pkg00/"].base_url == f"chains/src{chains - 1}/"
    assert governing["zzz/"].base_url == "zzz/own/"
    assert governing["zzz/"].custom_conditions == frozenset({"direct"})
