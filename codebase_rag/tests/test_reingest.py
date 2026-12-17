"""Scoped re-ingest (`GraphUpdater.reingest`) parity and safety invariants (#1524)."""

from __future__ import annotations

import contextlib
import errno
import hashlib
import json
import os
import random
from collections.abc import Callable, Mapping
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from loguru import logger

from codebase_rag import constants as cs
from codebase_rag import graph_updater as gu
from codebase_rag.capture import resolve_capture
from codebase_rag.checkout_state import state_file
from codebase_rag.config import settings
from codebase_rag.graph_updater import (
    CYPHER_PROJECT_MODULES,
    CYPHER_PROJECT_PY_MODULES,
    CYPHER_PROJECT_ROUTE_HANDLERS,
    GraphUpdater,
    ReingestAborted,
)
from codebase_rag.parser_loader import load_parsers
from codebase_rag.tests.conftest import create_and_run_updater
from codebase_rag.types_defs import ReingestReport
from evals.cgr_graph import _StatefulIngestor

PROJECT = "reingest_fixture"

FIXTURE: dict[str, str] = {
    "pkg/__init__.py": "",
    "pkg/util.py": "def helper():\n    return 1\n\n\ndef other():\n    return 2\n",
    "pkg/app.py": "from pkg.util import helper\n\n\ndef run():\n    return helper()\n",
    "pkg/unrelated.py": "def alone():\n    return 3\n",
    "main.py": "from pkg.app import run\n\n\ndef main():\n    run()\n",
}

Edit = Callable[[Path], tuple[list[str], list[str]]]
Snapshot = tuple[frozenset[tuple[str, str]], frozenset[tuple[str, ...]]]


def _write(root: Path, rel: str, text: str) -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _materialise(root: Path, files: Mapping[str, str] = FIXTURE) -> None:
    root.mkdir(parents=True, exist_ok=True)
    for rel, text in files.items():
        _write(root, rel, text)


def _snapshot(store: _StatefulIngestor) -> Snapshot:
    nodes = frozenset((label, str(uid)) for (label, uid) in store.nodes)
    edges = frozenset(
        (str(fl), str(fv), str(rel), str(tl), str(tv), repr(site))
        + tuple(sorted(f"{k}={v}" for k, v in store.props_for(e).items()))
        for e in store.keyed_edges
        for (fl, fv, rel, tl, tv, site) in [e]
    )
    return nodes, edges


def _diff(actual: Snapshot, expected: Snapshot) -> str:
    lines = []
    for kind, a, e in (
        ("node", actual[0], expected[0]),
        ("edge", actual[1], expected[1]),
    ):
        lines.extend(f"extra {kind}: {item}" for item in sorted(a - e))
        lines.extend(f"missing {kind}: {item}" for item in sorted(e - a))
    return "\n".join(lines)


def _updater(
    store: _StatefulIngestor, root: Path, project: str = PROJECT, **kwargs: object
) -> GraphUpdater:
    parsers, queries = load_parsers()
    return GraphUpdater(
        ingestor=store,
        repo_path=root,
        parsers=parsers,
        queries=queries,
        project_name=project,
        **kwargs,  # type: ignore[arg-type]
    )


def _clean_index(root: Path, project: str = PROJECT) -> Snapshot:
    store = _StatefulIngestor()
    _updater(store, root, project=project).run(force=True)
    return _snapshot(store)


def _warnings_during(action: Callable[[], object]) -> list[str]:
    lines: list[str] = []
    sink = logger.add(lambda message: lines.append(str(message)), level="WARNING")
    try:
        action()
    finally:
        logger.remove(sink)
    return lines


def _replace_utime(
    monkeypatch: pytest.MonkeyPatch, replacement: Callable[..., None]
) -> None:
    real = os.utime
    for capability in ("supports_fd", "supports_follow_symlinks"):
        supported = getattr(os, capability)
        if real in supported:
            monkeypatch.setattr(os, capability, supported | {replacement})
    monkeypatch.setattr(os, "utime", replacement)


def _failing_utime(path: object, times: object = None, **kwargs: object) -> None:
    raise OSError(1, "EPERM utime")


def _no_space(cache_path: Path) -> tuple[int, str]:
    raise OSError(errno.ENOSPC, "No space left on device")


def _writes(mock: MagicMock, query: str) -> list[dict]:
    return [
        c.args[1] if len(c.args) > 1 else c.kwargs.get("parameters", {})
        for c in mock.execute_write.call_args_list
        if c.args[0] == query
    ]


def _file_nodes(mock: MagicMock, path: Path) -> int:
    return sum(
        1
        for c in mock.ensure_node_batch.call_args_list
        if str(c.args[0]) == cs.NodeLabel.FILE.value
        and c.args[1].get(cs.KEY_NAME) == path.name
    )


def _edit_add(root: Path) -> tuple[list[str], list[str]]:
    _write(
        root, "pkg/util.py", FIXTURE["pkg/util.py"] + "\n\ndef fresh():\n    return 4\n"
    )
    _write(
        root,
        "pkg/app.py",
        "from pkg.util import helper, fresh\n\n\ndef run():\n    fresh()\n    return helper()\n",
    )
    return ["pkg/util.py", "pkg/app.py"], []


def _edit_rename(root: Path) -> tuple[list[str], list[str]]:
    _write(
        root,
        "pkg/util.py",
        "def helper2():\n    return 1\n\n\ndef other():\n    return 2\n",
    )
    return ["pkg/util.py"], []


SINGLE_EDITS: dict[str, Edit] = {
    "neutral_comment": lambda r: (
        _write(r, "pkg/util.py", (r / "pkg/util.py").read_text() + "# note\n")
        or (["pkg/util.py"], [])
    ),
    "add_function_and_call": _edit_add,
    "remove_call": lambda r: (
        _write(
            r,
            "pkg/app.py",
            "from pkg.util import helper\n\n\ndef run():\n    return 0\n",
        )
        or (["pkg/app.py"], [])
    ),
    "rename_callee": _edit_rename,
    "delete_file": lambda r: (
        (r / "pkg/unrelated.py").unlink() or ([], ["pkg/unrelated.py"])
    ),
    "create_file": lambda r: (
        _write(
            r,
            "pkg/extra.py",
            "from pkg.util import other\n\n\ndef extra():\n    return other()\n",
        )
        or (["pkg/extra.py"], [])
    ),
    "caller_of_caller": lambda r: (
        _write(
            r,
            "pkg/util.py",
            "def helper():\n    return 10\n\n\ndef other():\n    return 2\n",
        )
        or (["pkg/util.py"], [])
    ),
}


def _composite(seed: int) -> Edit:
    def apply(root: Path) -> tuple[list[str], list[str]]:
        rng = random.Random(seed)
        changed: dict[str, None] = {}
        deleted: dict[str, None] = {}
        for name in rng.sample(sorted(SINGLE_EDITS), k=3):
            if name == "delete_file" and not (root / "pkg/unrelated.py").exists():
                continue
            c, d = SINGLE_EDITS[name](root)
            for rel in c:
                deleted.pop(rel, None)
                changed[rel] = None
            for rel in d:
                changed.pop(rel, None)
                deleted[rel] = None
        return list(changed), list(deleted)

    return apply


class _Killed(BaseException):
    pass


class _QueryableSink:
    def __init__(
        self,
        project: str,
        modules: Mapping[str, str] | None = None,
        handlers: tuple[str, ...] = ("routes.get_user",),
    ) -> None:
        self.project = project
        self.modules = dict(
            modules or {f"{project}.routes": "routes.py", f"{project}.main": "main.py"}
        )
        self.handlers = handlers
        self.ensure_node_batch = MagicMock()
        self.ensure_relationship_batch = MagicMock()
        self.flush_all = MagicMock()
        self.execute_write = MagicMock()
        self.fetch_all = MagicMock(side_effect=self._fetch)

    def _fetch(self, query: str, params: object = None) -> list:
        if query in (CYPHER_PROJECT_MODULES, CYPHER_PROJECT_PY_MODULES):
            return [
                {"qualified_name": qn, "path": path}
                for qn, path in self.modules.items()
            ]
        if query == CYPHER_PROJECT_ROUTE_HANDLERS:
            return [
                {
                    "labels": ["Function"],
                    "qualified_name": f"{self.project}.{handler}",
                    "decorators": ["@router.get('/{user_id}')"],
                }
                for handler in self.handlers
            ]
        return []

    def stale_delete_qns(self) -> set[str]:
        return {
            qn.split(".", 1)[1]
            for c in self.execute_write.call_args_list
            if c.args
            and "EXPOSES" in c.args[0]
            and len(c.args) > 1
            and isinstance(c.args[1], dict)
            and "qns" in c.args[1]
            for qn in c.args[1]["qns"]
        }

    def exposes(self) -> set[tuple[str, str]]:
        rel = cs.RelationshipType.EXPOSES.value
        return {
            (c.args[0][2].split(".", 1)[1], c.args[2][2].split("::")[-1])
            for c in self.ensure_relationship_batch.call_args_list
            if str(c.args[1]) == rel
        }


def test_snapshot_oracle_and_reingest_matches_clean_index(tmp_path: Path) -> None:
    def build(sites: list[dict[str, object]]) -> _StatefulIngestor:
        st = _StatefulIngestor()
        st.ensure_node_batch("Function", {cs.KEY_QUALIFIED_NAME: "m.a"})
        st.ensure_node_batch("Function", {cs.KEY_QUALIFIED_NAME: "m.b"})
        for props in sites:
            st.ensure_relationship_batch(
                ("Function", cs.KEY_QUALIFIED_NAME, "m.a"),
                "CALLS",
                ("Function", cs.KEY_QUALIFIED_NAME, "m.b"),
                dict(props),
            )
        return st

    both = _snapshot(build([{"line": 10}, {"line": 10, "col": 4}]))
    one = _snapshot(build([{"line": 10, "col": 4}]))
    assert both != one
    assert one[1] < both[1]

    edits: list[tuple[str, Edit]] = [
        *SINGLE_EDITS.items(),
        ("composite_0", _composite(0)),
        ("composite_1", _composite(1)),
    ]
    for fresh in (False, True):
        for name, edit in edits:
            root = tmp_path / f"{fresh}_{name}" / PROJECT
            _materialise(root)
            store = _StatefulIngestor()
            updater = _updater(store, root)
            updater.run(force=True)
            changed, deleted = edit(root)
            if fresh:
                updater = _updater(store, root)
            updater.reingest(changed, deleted=deleted)
            actual = _snapshot(store)
            expected = _clean_index(root)
            assert actual == expected, (
                f"{name} (fresh={fresh}):\n{_diff(actual, expected)}"
            )


def test_same_stem_siblings_walk_order_and_rehydration(tmp_path: Path) -> None:
    sib_js = "export function helper() { return 1; }\n"
    sib_ts = "export function helper2(): number { return 2; }\n"
    sib_main = "import { helper } from './util';\n\nexport function go() { return helper(); }\n"

    cases = [
        (
            "add_loser",
            {"util.js": sib_js, "main.js": sib_main},
            {"util.ts": sib_ts},
            ["util.ts"],
            [],
        ),
        (
            "add_winner",
            {"util.ts": sib_ts, "main.js": sib_main},
            {"util.js": sib_js},
            ["util.js"],
            [],
        ),
        (
            "delete_winner",
            {"util.js": sib_js, "util.ts": sib_ts, "main.js": sib_main},
            {},
            [],
            ["util.js"],
        ),
        (
            "modify_loser",
            {"util.js": sib_js, "util.ts": sib_ts, "main.js": sib_main},
            {"util.ts": sib_ts.replace("return 2", "return 3")},
            ["util.ts"],
            [],
        ),
    ]
    for fresh in (False, True):
        for name, before, updates, changed, deleted in cases:
            root = tmp_path / f"{fresh}_{name}" / "sib"
            _materialise(root, before)
            store = _StatefulIngestor()
            updater = _updater(store, root, project="sib")
            updater.run(force=True)
            for rel in deleted:
                (root / rel).unlink()
            for rel, text in updates.items():
                _write(root, rel, text)
            if fresh:
                updater = _updater(store, root, project="sib")
            report = updater.reingest(changed, deleted=deleted)
            assert _snapshot(store) == _clean_index(root, project="sib"), name
            assert {*report.reparsed, *report.affected, *report.removed} == set(
                updater._reparsed_file_keys
            )

    # Module-path read failure aborts before deleting anything.
    r_abort = tmp_path / "abort" / "sib"
    _materialise(r_abort, {"util.js": sib_js, "util.ts": sib_ts, "main.js": sib_main})
    st_abort = _StatefulIngestor()
    _updater(st_abort, r_abort, project="sib").run(force=True)
    snap_before = _snapshot(st_abort)
    real_fetch = st_abort.fetch_all

    def failing(query: str, params: dict | None = None) -> list:
        if query == cs.CYPHER_PROJECT_MODULE_PATHS:
            raise RuntimeError("graph down")
        return real_fetch(query, params)

    st_abort.fetch_all = failing  # type: ignore[method-assign]
    _target = _updater(st_abort, r_abort, project="sib")
    with pytest.raises(ReingestAborted, match="module paths could not be read") as info:
        _target.reingest(["util.ts"])
    assert isinstance(info.value.__cause__, RuntimeError)
    assert _snapshot(st_abort) == snap_before

    # Fresh updater forgets deleted module's rehydrated qn.
    r_forget = tmp_path / "forget" / "sib"
    _materialise(
        r_forget,
        {
            "util.py": "def helper():\n    return 1\n",
            "main.py": "from util import helper\n\n\ndef go():\n    return helper()\n",
        },
    )
    st_f = _StatefulIngestor()
    _updater(st_f, r_forget, project="sib").run(force=True)
    (r_forget / "util.py").unlink()
    _write(r_forget, "main.py", "def go():\n    return 1\n")
    u_f = _updater(st_f, r_forget, project="sib")
    u_f.reingest(["main.py"], deleted=["util.py"])
    assert "sib.util" not in u_f.known_module_paths()
    assert "sib.main" in u_f.known_module_paths()

    # Reparses in canonical walk order across directories.
    r_order = tmp_path / "order"
    layout = ["z.py", "a.py", "sub/b.py", "sub/a.py", "sub/deep/c.py", "b.py"]
    _materialise(r_order, {rel: "def f():\n    return 1\n" for rel in layout})
    st_o = _StatefulIngestor()
    u_o = _updater(st_o, r_order, project="sib")
    u_o.run(force=True)
    walk_order = [key for _fp, key in u_o._collect_eligible_files()]
    seen: list[str] = []
    real_del = u_o._reingest_delete

    def spy(reparse: dict[str, Path], gone: dict[str, Path], hashes: dict) -> None:
        seen.extend(reparse)
        real_del(reparse, gone, hashes)

    u_o._reingest_delete = spy  # type: ignore[method-assign]
    shuffled = [layout[i] for i in (3, 0, 5, 2, 1, 4)]
    u_o.reingest(shuffled)
    assert seen == [k for k in walk_order if k in set(layout)]
    assert seen != shuffled


def test_hash_cache_publish_safety_backdating_and_symlink_replacement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Keeps hash cache current and removes deleted key.
    r1 = tmp_path / "c1" / PROJECT
    _materialise(r1)
    st1 = _StatefulIngestor()
    u1 = _updater(st1, r1)
    u1.run(force=True)
    cache1 = state_file(r1, cs.HASH_CACHE_FILENAME)
    changed, _ = _edit_add(r1)
    (r1 / "pkg/unrelated.py").unlink()
    u1.reingest(changed, deleted=["pkg/unrelated.py"])
    hashes = json.loads(cache1.read_text(encoding="utf-8"))
    for rel in changed:
        assert (
            hashes[rel]
            == hashlib.md5((r1 / rel).read_bytes(), usedforsecurity=False).hexdigest()
        )
    assert "pkg/unrelated.py" not in hashes

    # 2. Failed publish (cannot stamp & ENOSPC) keeps previous cache intact.
    for idx, (breaker, cause) in enumerate(
        [
            (lambda mp: _replace_utime(mp, _failing_utime), "EPERM utime"),
            (
                lambda mp: mp.setattr(gu, "_open_exclusive_temp", _no_space),
                "No space left",
            ),
        ]
    ):
        rp = tmp_path / f"pub{idx}" / PROJECT
        _materialise(rp)
        stp = _StatefulIngestor()
        up = _updater(stp, rp)
        up.run(force=True)
        cache = state_file(rp, cs.HASH_CACHE_FILENAME)
        before_bytes, before_mtime = cache.read_bytes(), cache.stat().st_mtime
        ch, dl = _edit_rename(rp)
        with monkeypatch.context() as mp:
            breaker(mp)
            warns = _warnings_during(lambda: up.reingest(ch, deleted=dl))
        assert any("Failed to save hash cache" in w and cause in w for w in warns)
        assert not any("Could not publish" in w for w in warns)
        assert cache.read_bytes() == before_bytes
        assert cache.stat().st_mtime == before_mtime
        _updater(stp, rp).run(force=False)
        assert _snapshot(stp) == _clean_index(rp)

    # 3. Cache owing EXPOSES cleanup is removed on failed publish, or warns if unlink also fails.
    for unlink_fails in (False, True):
        rc = tmp_path / f"clean_{unlink_fails}" / PROJECT
        _materialise(rc)
        stc = _StatefulIngestor()
        uc = _updater(stc, rc)
        uc.run(force=True)
        cache = state_file(rc, cs.HASH_CACHE_FILENAME)
        ch, dl = _edit_rename(rc)

        def kept_map(cleared_by_this_run: bool, *, _u: GraphUpdater = uc) -> None:
            _u._exposes_map_kept = True

        with monkeypatch.context() as mp:
            mp.setattr(uc, "_record_exposes_cleanup", kept_map)
            _replace_utime(mp, _failing_utime)
            if unlink_fails:
                real_unlink = Path.unlink

                def fail_unlink(
                    self: Path, missing_ok: bool = False, *, _c: Path = cache
                ) -> None:
                    if self == _c:
                        raise OSError(1, "EPERM unlink")
                    real_unlink(self, missing_ok=missing_ok)

                mp.setattr(Path, "unlink", fail_unlink)
            warns = _warnings_during(lambda: uc.reingest(ch, deleted=dl))
        assert any("Could not publish" in w for w in warns)
        if unlink_fails:
            assert cache.exists()
            assert any("Could not remove" in w and "EPERM unlink" in w for w in warns)
        else:
            assert not cache.exists()

    # 4. Does not hide unreported edits & publishes cache already stamped even if killed at restamp.
    r4 = tmp_path / "stamp" / PROJECT
    _materialise(r4)
    st4 = _StatefulIngestor()
    u4 = _updater(st4, r4)
    u4.run(force=True)
    c4 = state_file(r4, cs.HASH_CACHE_FILENAME)
    observed = c4.stat().st_mtime - 60
    os.utime(c4, (observed, observed))
    _write(
        r4, "pkg/util.py", FIXTURE["pkg/util.py"] + "\n\ndef fresh():\n    return 4\n"
    )
    _write(
        r4,
        "pkg/unrelated.py",
        FIXTURE["pkg/unrelated.py"] + "\n\ndef added():\n    return 5\n",
    )
    for rel in ("pkg/util.py", "pkg/unrelated.py"):
        os.utime(r4 / rel, (observed + 1, observed + 1))

    real_utime = os.utime

    def killed_at_restamp(
        path: int | str | os.PathLike[str],
        times: tuple[float, float] | None = None,
        **kwargs: bool,
    ) -> None:
        if not isinstance(path, int) and Path(path) == c4:
            raise _Killed
        real_utime(path, times, **kwargs)

    with monkeypatch.context() as mp, contextlib.suppress(_Killed):
        _replace_utime(mp, killed_at_restamp)
        u4.reingest(["pkg/util.py"])
    assert c4.stat().st_mtime == observed
    later = _updater(st4, r4)
    later.run(force=False)
    assert later._reparsed_file_keys == {"pkg/unrelated.py"}
    assert _snapshot(st4) == _clean_index(r4)

    # 5. Replaces symlink at cache path instead of writing through it.
    if os.name != "nt":
        r5 = tmp_path / "sym" / PROJECT
        _materialise(r5)
        st5 = _StatefulIngestor()
        u5 = _updater(st5, r5)
        u5.run(force=True)
        c5 = state_file(r5, cs.HASH_CACHE_FILENAME)
        target = tmp_path / "elsewhere.json"
        orig = c5.read_text(encoding="utf-8")
        target.write_text(orig, encoding="utf-8")
        c5.unlink()
        c5.symlink_to(target)
        ch5, dl5 = _edit_add(r5)
        u5.reingest(ch5, deleted=dl5)
        assert target.read_text(encoding="utf-8") == orig
        assert not c5.is_symlink()


def test_type_annotation_edges_replaced_and_preserved_across_reingest(
    tmp_path: Path,
) -> None:
    typed_files = {
        "types_.py": "class A:\n    pass\n\n\nclass B:\n    pass\n",
        "mod.py": "from types_ import A, B\n\n\ndef f(x: A) -> A:\n    return x\n",
    }
    for fresh in (False, True):
        r1 = tmp_path / f"rep_{fresh}" / PROJECT
        _materialise(r1, typed_files)
        st1 = _StatefulIngestor()
        u1 = _updater(st1, r1)
        u1.run(force=True)
        _write(r1, "mod.py", typed_files["mod.py"].replace("A", "B"))
        if fresh:
            u1 = _updater(st1, r1)
        u1.reingest(["mod.py"])
        actual = _snapshot(st1)
        assert actual == _clean_index(r1)
        assert {
            (e[1], e[2], e[4])
            for e in actual[1]
            if e[2]
            in (cs.RelationshipType.RETURNS.value, cs.RelationshipType.ACCEPTS.value)
        } == {
            (
                f"{PROJECT}.mod.f",
                cs.RelationshipType.RETURNS.value,
                f"{PROJECT}.types_.B",
            ),
            (
                f"{PROJECT}.mod.f",
                cs.RelationshipType.ACCEPTS.value,
                f"{PROJECT}.types_.B",
            ),
        }

        r2 = tmp_path / f"keep_{fresh}" / PROJECT
        _materialise(
            r2,
            {
                "types_.py": "class Widget:\n    pass\n",
                "mod.py": "def f(x: Widget) -> Widget:\n    return x\n",
            },
        )
        st2 = _StatefulIngestor()
        u2 = _updater(st2, r2)
        u2.run(force=True)
        _write(r2, "types_.py", "class Widget:\n    pass\n\n\nclass Other:\n    pass\n")
        if fresh:
            u2 = _updater(st2, r2)
        rep = u2.reingest(["types_.py"])
        assert rep.affected == ()
        assert _snapshot(st2) == _clean_index(r2)


def test_reporting_refusals_ignore_rules_noop_and_inbound_abort(tmp_path: Path) -> None:
    root = tmp_path / "ops" / PROJECT
    _materialise(root)
    store = _StatefulIngestor()
    updater = _updater(store, root)
    updater.run(force=True)

    # Refusals: outside repo & directory.
    before = _snapshot(store)
    with pytest.raises(ValueError, match="outside the repository"):
        updater.reingest(["../escape.py"])
    with pytest.raises(ValueError, match="outside the repository"):
        updater.reingest([], deleted=[root.parent / "other.py"])
    with pytest.raises(ValueError, match="a directory"):
        updater.reingest(["pkg"])
    assert _snapshot(store) == before

    # No-op.
    noop_store = MagicMock()
    assert _updater(noop_store, root).reingest([]) == ReingestReport(
        (), (), (), (), 0.0
    )
    noop_store.flush_all.assert_not_called()

    # Inbound capture failure aborts on warm updater.
    real_fetch = store.fetch_all

    def fail_inbound(query: str, params: object = None) -> list:
        if query == cs.CYPHER_INBOUND_EDGES:
            raise RuntimeError("inbound-edge query outage")
        return real_fetch(query, params)  # type: ignore[arg-type]

    store.fetch_all = fail_inbound  # type: ignore[method-assign]
    with pytest.raises(ReingestAborted, match="inbound-edge query outage"):
        updater.reingest(["pkg/util.py"])
    assert _snapshot(store) == before
    store.fetch_all = real_fetch  # type: ignore[method-assign]

    # Absent path via `paths` counts as removed; dependents/removals reported.
    (root / "pkg/unrelated.py").unlink()
    rep_abs = updater.reingest(["pkg/unrelated.py"])
    assert rep_abs.removed == ("pkg/unrelated.py",)
    assert (cs.NodeLabel.MODULE.value, f"{PROJECT}.pkg.unrelated") not in store.nodes

    ch, _ = _edit_rename(root)
    rep = updater.reingest(ch)
    assert rep.reparsed == ("pkg/util.py",)
    assert rep.affected == ("pkg/app.py",)
    assert rep.elapsed_ms > 0

    # Ignore rules skip ignored dirs, suffixes, and cli excludes on both `paths` and `deleted`.
    r_ign = tmp_path / "ign" / PROJECT
    _materialise(r_ign)
    st_ign = _StatefulIngestor()
    u_ign = _updater(st_ign, r_ign, exclude_paths=frozenset({"vendor"}))
    u_ign.run(force=True)
    snap_ign = _snapshot(st_ign)
    for rel in ("node_modules/leak.py", "pkg/bundle.min.js", "vendor/v.py"):
        _write(r_ign, rel, "def leaked():\n    return 1\n")
        for via_deleted in (False, True):
            r_skip = (
                u_ign.reingest([], deleted=[rel])
                if via_deleted
                else u_ign.reingest([rel])
            )
            assert r_skip.skipped == (rel,)
            assert not r_skip.reparsed
            assert not r_skip.affected
            assert not r_skip.removed
    assert _snapshot(st_ign) == snap_ign


def test_reappeared_deleted_path_and_directory_replacement_races(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for idx, changed in enumerate(([], ["pkg/util.py"])):
        root = tmp_path / f"reapp_{idx}" / PROJECT
        _materialise(root)
        store = _StatefulIngestor()
        updater = _updater(store, root)
        updater.run(force=True)
        _write(root, "pkg/util.py", "def helper():\n    return 99\n")
        report = updater.reingest(changed, deleted=["pkg/util.py"])
        assert report.removed == ()
        assert "pkg/util.py" in report.reparsed
        assert (
            cs.NodeLabel.FUNCTION.value,
            f"{PROJECT}.pkg.util.helper",
        ) in store.nodes
        assert (
            cs.NodeLabel.FUNCTION.value,
            f"{PROJECT}.pkg.util.other",
        ) not in store.nodes
        assert _snapshot(store) == _clean_index(root)

    # Race: file replaced by directory between split and read is not reported as reparsed.
    r_race = tmp_path / "race_dir" / PROJECT
    _materialise(r_race)
    st_r = _StatefulIngestor()
    u_r = _updater(st_r, r_race)
    u_r.run(force=True)
    real_split = GraphUpdater._reingest_split

    def racing_split(
        self: GraphUpdater, paths: object, deleted: object
    ) -> tuple[dict[str, Path], dict[str, Path], set[str]]:
        present, gone, skipped = real_split(self, paths, deleted)
        if "pkg/util.py" in present:
            present["pkg/util.py"].unlink()
            present["pkg/util.py"].mkdir()
        return present, gone, skipped

    monkeypatch.setattr(GraphUpdater, "_reingest_split", racing_split)
    assert "pkg/util.py" not in u_r.reingest([], deleted=["pkg/util.py"]).reparsed
    monkeypatch.undo()

    # Pre-existing directory replacement still deletes stale Module.
    r_dir = tmp_path / "dir_repl" / PROJECT
    _materialise(r_dir)
    st_d = _StatefulIngestor()
    u_d = _updater(st_d, r_dir)
    u_d.run(force=True)
    (r_dir / "pkg/util.py").unlink()
    (r_dir / "pkg/util.py").mkdir()
    rep_d = u_d.reingest([], deleted=["pkg/util.py"])
    assert rep_d.removed == ("pkg/util.py",)
    assert (cs.NodeLabel.MODULE.value, f"{PROJECT}.pkg.util") not in st_d.nodes


_ON_THE_ENGINE = {".go": cs.SupportedLanguage.GO}
_ON_THE_ENGINE_STEPS = {
    cs.SupportedLanguage.GO: (["_run_go_frontend"], ["_rehydrate_go_type_locations"])
}


def test_language_frontends_and_libclang_rerun_on_reingest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    all_names = [
        "_run_go_frontend",
        "_rehydrate_go_type_locations",
        "_rehydrate_function_locations",
        "_join_go_implements",
        "_run_csharp_frontend",
        "_rehydrate_csharp_type_locations",
        "_join_csharp_partials",
        "_run_java_frontend",
        "_run_python_frontend",
    ]
    for filename, expected, not_expected in (
        # Python's path for Go; on the engine, see `_ON_THE_ENGINE`.
        (
            "svc.go",
            [
                "_run_go_frontend",
                "_rehydrate_go_type_locations",
                "_rehydrate_function_locations",
                "_join_go_implements",
            ],
            ["_run_csharp_frontend", "_run_java_frontend"],
        ),
        (
            "Svc.cs",
            [
                "_run_csharp_frontend",
                "_rehydrate_csharp_type_locations",
                "_join_csharp_partials",
            ],
            ["_run_go_frontend"],
        ),
        (
            "Svc.java",
            ["_run_java_frontend", "_rehydrate_function_locations"],
            ["_run_go_frontend"],
        ),
        (
            "app.py",
            ["_run_python_frontend"],
            ["_run_go_frontend", "_run_csharp_frontend", "_run_java_frontend"],
        ),
    ):
        repo = tmp_path / f"fe_{filename}"
        repo.mkdir()
        updater = create_and_run_updater(repo, MagicMock())
        language = _ON_THE_ENGINE.get(Path(filename).suffix)
        if language in updater.rust_languages:
            # The engine's driver runs the type checker again, and nothing of
            # the language's tables is read back (test_go_engine_incremental.py).
            expected, read_back = _ON_THE_ENGINE_STEPS[language]
            not_expected = [*not_expected, *read_back]
        mocks = {n: MagicMock() for n in all_names}
        for n, m in mocks.items():
            setattr(updater, n, m)
        path = repo / filename
        path.write_text("// change\n", encoding="utf-8")
        updater.reingest([path])
        assert all(mocks[n].called for n in expected), filename
        assert all(not mocks[n].called for n in not_expected), filename

    # Deletion also reruns frontend.
    r_del = tmp_path / "fe_del"
    r_del.mkdir()
    gone = r_del / "gone.go"
    gone.write_text("package x\n", encoding="utf-8")
    u_del = create_and_run_updater(r_del, MagicMock())
    gone.unlink()
    run_go = MagicMock()
    u_del._run_go_frontend = run_go  # type: ignore[method-assign]
    u_del.reingest([], deleted=[gone])
    run_go.assert_called_once()

    # LIBCLANG runs before parse for C++ and does not run for Python.
    monkeypatch.setattr(settings, "CPP_FRONTEND", cs.CppFrontend.LIBCLANG)
    r_cpp = tmp_path / "fe_cpp"
    r_cpp.mkdir()
    cpp_p = r_cpp / "a.cpp"
    py_p = r_cpp / "a.py"
    cpp_p.write_text("int f() { return 1; }\n", encoding="utf-8")
    py_p.write_text("x = 1\n", encoding="utf-8")
    u_cpp = create_and_run_updater(r_cpp, MagicMock())
    order: list[str] = []
    u_cpp._run_cpp_frontend = MagicMock(side_effect=lambda: order.append("frontend"))  # type: ignore[method-assign]
    orig_proc = u_cpp._process_single_file
    u_cpp._process_single_file = lambda *a, **kw: (
        order.append("parse"),
        orig_proc(*a, **kw),
    )  # type: ignore[method-assign]
    u_cpp.reingest([cpp_p])
    assert order[:2] == ["frontend", "parse"]
    order.clear()
    u_cpp.reingest([py_p])
    assert "frontend" not in order


def test_scoped_call_pass_deletes_secondary_tier_and_non_code_files(
    tmp_path: Path, mock_ingestor: MagicMock
) -> None:
    # Full and scoped call pass agree on subset.
    r_sub = tmp_path / "sub" / PROJECT
    _materialise(r_sub)
    st = _StatefulIngestor()
    u = _updater(st, r_sub)
    u.run(force=True)
    before = {e for e in st.edges if e[2] == cs.RelationshipType.CALLS.value}
    st.reset_edges()
    u.factory.call_processor.reset_resolution_caches()
    u._process_function_calls(only={r_sub / "pkg/app.py"})
    scoped = {e for e in st.edges if e[2] == cs.RelationshipType.CALLS.value}
    assert scoped
    assert scoped == {e for e in before if e[1] == f"{PROJECT}.pkg.app.run"}

    # Project-scoped Module delete, abs-path File delete, secondary tier, parse-once, non-code File.
    repo = tmp_path / "contract"
    repo.mkdir()
    for name, body in (
        ("mod.py", "def f():\n    return 1\n"),
        ("notes.md", "# notes\n"),
        ("app.rb", "def f; 1; end\n"),
        ("config.json", "{}"),
    ):
        (repo / name).write_text(body, encoding="utf-8")
    mock = mock_ingestor
    u2 = create_and_run_updater(repo, mock)
    secondary = MagicMock(return_value=True)
    u2.process_with_secondary_tier = secondary  # type: ignore[method-assign]
    mock.reset_mock()

    u2.reingest(["mod.py"])
    assert _writes(mock, cs.CYPHER_DELETE_MODULE) == [
        {
            cs.KEY_PATH: "mod.py",
            cs.KEY_PROJECT_NAME: u2.project_name,
            cs.KEY_PROJECT_PREFIX: f"{u2.project_name}.",
            cs.KEY_NESTED_PROJECTS: [],
        }
    ]
    assert _writes(mock, cs.CYPHER_DELETE_FILE) == []
    secondary.assert_not_called()
    assert _file_nodes(mock, repo / "mod.py") == 1

    mock.reset_mock()
    u2.reingest([repo / "config.json"])
    assert _file_nodes(mock, repo / "config.json") == 1

    for sec_name in ("notes.md", "app.rb"):
        secondary.reset_mock()
        u2.reingest([repo / sec_name])
        secondary.assert_called_once_with(repo / sec_name)

    gone = repo / "notes.md"
    gone.unlink()
    mock.reset_mock()
    u2.reingest([], deleted=[gone])
    assert _writes(mock, cs.CYPHER_DELETE_FILE) == [
        {cs.KEY_PATH: gone.resolve().as_posix()}
    ]
    assert len(_writes(mock, cs.CYPHER_DELETE_MODULE)) == 1


def test_cpp_reingest_keeps_deferred_relationships(tmp_path: Path) -> None:
    parsers, _ = load_parsers()
    if cs.SupportedLanguage.CPP not in parsers:
        pytest.skip("cpp parser not available")
    cpp_fixture = {
        "base.h": "class Base {\n public:\n  virtual int run();\n};\n",
        "derived.h": '#include "base.h"\n\nclass Derived : public Base {\n public:\n  int run() override;\n};\n',
        "derived.cpp": '#include "derived.h"\n\nint Derived::run() { return 1; }\n',
    }
    deferred_rels = {
        cs.RelationshipType.INHERITS.value,
        cs.RelationshipType.IMPORTS.value,
        cs.RelationshipType.DEFINES_METHOD.value,
        cs.RelationshipType.OVERRIDES.value,
    }
    for edited in ("derived.h", "derived.cpp", "base.h"):
        root = tmp_path / f"cpp_{edited}"
        _materialise(root, cpp_fixture)
        store = _StatefulIngestor()
        updater = _updater(store, root)
        updater.run(force=True)
        before = _snapshot(store)
        assert deferred_rels <= {e[2] for e in before[1]}
        path = root / edited
        path.write_text(path.read_text() + "// touched\n", encoding="utf-8")
        updater.reingest([path])
        actual = _snapshot(store)
        known = before[0]

        def _def(snap: Snapshot) -> frozenset[tuple[str, ...]]:
            return frozenset(
                e
                for e in snap[1]
                if e[2] in deferred_rels
                and (e[0], e[1]) in known
                and (e[3], e[4]) in known
            )

        assert _def(actual) == _def(before), edited
        assert known <= actual[0], edited


def test_mount_prefix_edits_reemit_and_rehydrate_nested_routers(tmp_path: Path) -> None:
    routes_py = (
        "from fastapi import APIRouter\n\nrouter = APIRouter(prefix='/users')\n\n\n"
        "@router.get('/{user_id}')\ndef get_user(user_id: int):\n    return {}\n"
    )
    io_cap = resolve_capture([cs.CaptureGroup.IO.value])

    # 1. Direct mount edit re-emits handler under new prefix & deletes stale EXPOSES.
    r1 = tmp_path / "mounts"
    main_tpl = (
        "from fastapi import FastAPI\n\nimport routes\n\napp = FastAPI()\n"
        "app.include_router(routes.router, prefix='{prefix}')\n"
    )
    _materialise(
        r1, {"routes.py": routes_py, "main.py": main_tpl.format(prefix="/api")}
    )
    s1 = _QueryableSink("mounts")
    u1 = _updater(s1, r1, project="mounts", capture=io_cap)  # type: ignore[arg-type]
    u1.run()
    assert s1.exposes() == {("routes.get_user", "GET /api/users/{user_id}")}
    s1.ensure_relationship_batch.reset_mock()
    s1.execute_write.reset_mock()
    _write(r1, "main.py", main_tpl.format(prefix="/v2"))
    u1.reingest(["main.py"])
    assert s1.exposes() == {("routes.get_user", "GET /v2/users/{user_id}")}
    assert any(
        c.args and "EXPOSES" in c.args[0] for c in s1.execute_write.call_args_list
    )

    # 2. Package-root mount edit leaves unrelated routers alone.
    r2 = tmp_path / "rootp"
    main2 = (
        "from fastapi import FastAPI\n\nfrom . import helper\nimport routes\n\n"
        "app = FastAPI()\napp.include_router(routes.router, prefix='{prefix}')\n"
    )
    _materialise(
        r2,
        {
            "__init__.py": "def helper():\n    return 1\n",
            "routes.py": routes_py,
            "other.py": routes_py.replace("/users", "/things"),
            "main.py": main2.format(prefix="/api"),
            "app2.py": "from fastapi import FastAPI\n\nimport other\n\napp = FastAPI()\napp.include_router(other.router, prefix='/second')\n",
        },
    )
    s2 = _QueryableSink("rootp", handlers=("routes.get_user", "other.get_user"))
    u2 = _updater(s2, r2, project="rootp", capture=io_cap)  # type: ignore[arg-type]
    u2.run()
    s2.modules = {
        qn: p.relative_to(r2).as_posix()
        for qn, p in u2.factory.definition_processor.module_qn_to_file_path.items()
    }
    s2.ensure_relationship_batch.reset_mock()
    s2.execute_write.reset_mock()
    _write(r2, "main.py", main2.format(prefix="/v2"))
    u2.reingest(["main.py"])
    assert s2.exposes() == {("routes.get_user", "GET /v2/users/{user_id}")}
    assert s2.stale_delete_qns() == {"routes.get_user"}

    # 3. Nested router chain rehydrated across two imports.
    r3 = tmp_path / "nest"
    main3 = (
        "from fastapi import FastAPI\n\nfrom api import api_router\n\n"
        "app = FastAPI()\napp.include_router(api_router, prefix='{prefix}')\n"
    )
    _materialise(
        r3,
        {
            "routes.py": routes_py,
            "api.py": "from fastapi import APIRouter\n\nimport routes\n\napi_router = APIRouter()\napi_router.include_router(routes.router)\n",
            "main.py": main3.format(prefix="/api/v1"),
        },
    )
    s3 = _QueryableSink(
        "nest",
        modules={
            "nest.routes": "routes.py",
            "nest.api": "api.py",
            "nest.main": "main.py",
        },
    )
    u3 = _updater(s3, r3, project="nest", capture=io_cap)  # type: ignore[arg-type]
    u3.run()
    s3.ensure_relationship_batch.reset_mock()
    s3.execute_write.reset_mock()
    _write(r3, "main.py", main3.format(prefix="/api/v2"))
    u3.reingest(["main.py"])
    assert s3.exposes() == {("routes.get_user", "GET /api/v2/users/{user_id}")}
    assert s3.stale_delete_qns() == {"routes.get_user"}
