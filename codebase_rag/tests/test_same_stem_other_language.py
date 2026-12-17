"""A same-stem file in another language takes no name from its sibling (#2586).

Module qns drop the extension, so `util.py` and `util.js` both derive
`proj.util`. The first file in walk order used to keep that bare name and the
other was suffixed, so adding `util.js` beside an indexed `util.py` renamed the
Python module to `proj.util.py` and handed `proj.util.helper` to the JS
function: every stored name (a gloss, an MCP client, a saved query) went on
resolving, silently, to code in another language. The Python importer's CALLS
and IMPORTS edges followed the name to the JS file too, and on an incremental
sync the added file lost its own CALLS until a fresh index.

Qualified names stay a function of the tree (a fresh index and an incremental
sync agree, issues #1569 and #2022), so whichever of the two arrives second
changes the tree the other is named in. Only one rule never hands a name to a
different file: a stem shared across language families has no bare module, and
each file carries its own extension (`proj.util.py`, `proj.util.js`). Importers
still write the bare name and land on the file of their own language.
"""

from __future__ import annotations

import os
from pathlib import Path

from codebase_rag import constants as cs
from codebase_rag.checkout_state import state_file
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from evals.cgr_graph import _StatefulIngestor

PY_UTIL = "def helper():\n    return 1\n\n\ndef main():\n    return helper()\n"
PY_APP = "from util import helper\n\n\ndef run():\n    return helper()\n"
JS_UTIL = (
    "function jsHelper() {\n  return 2;\n}\n"
    "function helper() {\n  return jsHelper() + [1, 2].map(jsHelper).length;\n}\n"
    "module.exports = { helper };\n"
)
JS_APP = (
    "const { helper } = require('./util');\nfunction go() {\n  return helper();\n}\n"
)
TS_UTIL = "export function helper(): number {\n  return 3;\n}\n"
GO_UTIL = "package util\n\nfunc Helper() int {\n\treturn 4\n}\n"

_ABSOLUTE = {cs.NodeLabel.FOLDER.value, cs.NodeLabel.PACKAGE.value}
_DEFINITIONS = {
    cs.NodeLabel.FUNCTION.value,
    cs.NodeLabel.METHOD.value,
    cs.NodeLabel.CLASS.value,
    cs.NodeLabel.MODULE.value,
}
Snapshot = tuple[frozenset[tuple[str, str]], frozenset[tuple[str, ...]]]


class _BufferingStore(_StatefulIngestor):
    """The emulator, with node writes landing only at flush.

    The real ingestor batches writes and a mid-run read does not see the
    unflushed ones, so a registration this run made and then lost is not
    quietly read back from the graph as it is from a write-through fake.
    """

    def __init__(self) -> None:
        super().__init__()
        self._pending: list[tuple[str, dict[str, object]]] = []

    def ensure_node_batch(self, label: str, properties: dict[str, object]) -> None:
        self._pending.append((label, properties))

    def flush_all(self) -> None:
        for label, properties in self._pending:
            super().ensure_node_batch(label, properties)
        self._pending = []


def _write(root: Path, files: dict[str, str]) -> None:
    root.mkdir(parents=True, exist_ok=True)
    for rel, text in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")


def _updater(
    store: _StatefulIngestor, root: Path, exclude: frozenset[str] | None = None
) -> GraphUpdater:
    parsers, queries = load_parsers()
    return GraphUpdater(
        ingestor=store,
        repo_path=root,
        parsers=parsers,
        queries=queries,
        project_name="proj",
        exclude_paths=exclude,
    )


def _index(
    store: _StatefulIngestor,
    root: Path,
    force: bool,
    exclude: frozenset[str] | None = None,
) -> None:
    _updater(store, root, exclude).run(force=force)
    store.flush_all()


def _bump(root: Path, *rels: str) -> None:
    # Past the cache's mtime, so the next run sees the change even within
    # the filesystem's timestamp resolution.
    cache_mtime = state_file(root, cs.HASH_CACHE_FILENAME).stat().st_mtime
    for rel in (*rels, "."):
        os.utime(root / rel, (cache_mtime + 1, cache_mtime + 1))


def _names_by_path(store: _StatefulIngestor) -> dict[str, str]:
    """Qualified name -> the file of the definition or module holding it."""
    return {
        str(uid): str(props.get(cs.KEY_PATH))
        for (label, uid), props in store.nodes.items()
        if label in _DEFINITIONS
    }


def _edges(store: _StatefulIngestor, rel: cs.RelationshipType) -> set[tuple[str, str]]:
    paths = _names_by_path(store)
    return {
        (
            paths.get(str(fv), "?") + ":" + str(fv),
            paths.get(str(tv), "?") + ":" + str(tv),
        )
        for (_fl, fv, r, _tl, tv) in store.edges
        if r == rel
    }


def _snapshot(store: _StatefulIngestor, root: Path) -> Snapshot:
    prefix = root.resolve().as_posix() + "/"

    def norm(label: str, uid: str) -> str:
        return (
            uid[len(prefix) :] if label in _ABSOLUTE and uid.startswith(prefix) else uid
        )

    nodes = frozenset(
        (label, norm(label, str(uid)))
        for (label, uid) in store.nodes
        if label != cs.NodeLabel.FILE.value
    )
    edges = frozenset(
        (str(fl), norm(str(fl), str(fv)), str(rel), str(tl), norm(str(tl), str(tv)))
        for (fl, fv, rel, tl, tv) in store.edges
        if cs.NodeLabel.FILE.value not in (fl, tl)
    )
    return nodes, edges


def _clean(tmp_path: Path, files: dict[str, str]) -> Snapshot:
    root = tmp_path / "clean" / "proj"
    _write(root, files)
    store = _StatefulIngestor()
    _index(store, root, force=True)
    return _snapshot(store, root)


def _module_qns(store: _StatefulIngestor) -> dict[str, str]:
    """Module path -> its qualified name."""
    return {
        str(props.get(cs.KEY_PATH)): str(uid)
        for (label, uid), props in store.nodes.items()
        if label == cs.NodeLabel.MODULE.value
    }


def test_cross_language_sibling_naming_order_and_removal(tmp_path: Path) -> None:
    # Adding a sibling never hands it an existing name; removing it restores the graph.
    for reuse in (False, True):
        case_dir = tmp_path / f"reuse_{reuse}"
        root = case_dir / "proj"
        _write(root, {"util.py": PY_UTIL, "app.py": PY_APP})
        store = _StatefulIngestor()
        updater = _updater(store, root)
        updater.run(force=True)
        before = _snapshot(store, root)
        held = {qn for qn, p in _names_by_path(store).items() if p == "util.py"}
        assert "proj.util.helper" in held

        _write(root, {"util.js": JS_UTIL})
        _bump(root, "util.js")
        (updater if reuse else _updater(store, root)).run(force=False)
        after = _names_by_path(store)
        assert not {
            qn: after[qn] for qn in held if after.get(qn, "util.py") != "util.py"
        }
        assert _snapshot(store, root) == _clean(
            case_dir, {"util.py": PY_UTIL, "app.py": PY_APP, "util.js": JS_UTIL}
        )

        (root / "util.js").unlink()
        _bump(root)
        (updater if reuse else _updater(store, root)).run(force=False)
        assert _snapshot(store, root) == before

    # Cross-language pairs get identical extension-qualified names regardless of order.
    for idx, (first, second) in enumerate(
        (
            (("util.py", PY_UTIL), ("util.js", JS_UTIL)),
            (("util.js", JS_UTIL), ("util.py", PY_UTIL)),
            (("util.py", PY_UTIL), ("util.ts", TS_UTIL)),
            (("util.go", GO_UTIL), ("util.py", PY_UTIL)),
        )
    ):
        case_dir = tmp_path / f"pair_{idx}"
        root = case_dir / "proj"
        _write(root, dict([first]))
        store = _StatefulIngestor()
        _index(store, root, force=True)
        assert _module_qns(store) == {first[0]: "proj.util"}
        _write(root, dict([second]))
        _bump(root, second[0])
        _index(store, root, force=False)
        assert _module_qns(store) == {
            first[0]: f"proj.{first[0]}",
            second[0]: f"proj.{second[0]}",
        }
        assert _snapshot(store, root) == _clean(case_dir, dict([first, second]))


def test_callers_importers_and_submodules_keep_to_their_own_language(
    tmp_path: Path,
) -> None:
    python_side = {"util.py": PY_UTIL, "app.py": PY_APP}
    js_side = {"util.js": JS_UTIL, "jsapp.js": JS_APP}
    for incremental in (False, True):
        root = tmp_path / f"inc_{incremental}" / "proj"
        store = _StatefulIngestor()
        if incremental:
            _write(root, python_side)
            _index(store, root, force=True)
            _write(root, js_side)
            _bump(root, *js_side)
        else:
            _write(root, {**python_side, **js_side})
        _index(store, root, force=not incremental)

        calls = _edges(store, cs.RelationshipType.CALLS)
        assert ("app.py:proj.app.run", "util.py:proj.util.py.helper") in calls
        assert ("jsapp.js:proj.jsapp.go", "util.js:proj.util.js.helper") in calls
        assert not any(
            s.startswith("app.py:") and d.startswith("util.js:") for s, d in calls
        )
        imports = _edges(store, cs.RelationshipType.IMPORTS)
        assert ("app.py:proj.app", "util.py:proj.util.py") in imports
        assert ("jsapp.js:proj.jsapp", "util.js:proj.util.js") in imports
        assert not any(s.startswith("app.py:") and "util.js" in d for s, d in imports)

    # Real submodule under the stem stays at `proj.util.sub`.
    sub_root = tmp_path / "sub" / "proj"
    _write(
        sub_root,
        {
            "util.py": PY_UTIL,
            "util.js": JS_UTIL,
            "util/sub.py": "def deep():\n    return 5\n",
            "app.py": "from util.sub import deep\n\n\ndef run():\n    return deep()\n",
        },
    )
    sub_store = _StatefulIngestor()
    _index(sub_store, sub_root, force=True)
    assert ("app.py:proj.app.run", "util/sub.py:proj.util.sub.deep") in _edges(
        sub_store, cs.RelationshipType.CALLS
    )
    assert ("app.py:proj.app", "util/sub.py:proj.util.sub") in _edges(
        sub_store, cs.RelationshipType.IMPORTS
    )

    # Lone Python file takes no cross-language JS/TS calls or imports; adding util.js
    # binds them, and deleting util.js drops them without falling back to util.py.
    iso_case = tmp_path / "iso"
    iso_root = iso_case / "proj"
    _write(
        iso_root,
        {
            "util.py": PY_UTIL,
            "main.js": JS_APP,
            "boot.ts": (
                "import { helper } from './util';\n"
                "export function boot(): number {\n  return helper();\n}\n"
            ),
        },
    )
    iso_store = _StatefulIngestor()
    updater = _updater(iso_store, iso_root)
    updater.run(force=True)
    for rel in (cs.RelationshipType.CALLS, cs.RelationshipType.IMPORTS):
        assert not any(
            "util.py" in dst
            for src, dst in _edges(iso_store, rel)
            if "main.js" in src or "boot.ts" in src
        )

    _write(iso_root, {"util.js": JS_UTIL})
    _bump(iso_root, "util.js")
    updater.run(force=False)
    assert ("main.js:proj.main.go", "util.js:proj.util.js.helper") in _edges(
        iso_store, cs.RelationshipType.CALLS
    )

    (iso_root / "util.js").unlink()
    _bump(iso_root)
    _updater(iso_store, iso_root).run(force=False)
    for rel in (cs.RelationshipType.CALLS, cs.RelationshipType.IMPORTS):
        assert not any(
            "util.py" in dst for src, dst in _edges(iso_store, rel) if "main.js" in src
        )


def test_watcher_reingest_and_buffered_incremental_sync(tmp_path: Path) -> None:
    python_side = {"util.py": PY_UTIL, "app.py": PY_APP}
    for fresh_updater in (False, True):
        for step in ("add", "delete"):
            case_dir = tmp_path / f"watch_{fresh_updater}_{step}"
            root = case_dir / "proj"
            _write(
                root,
                python_side if step == "add" else {**python_side, "util.js": JS_UTIL},
            )
            store = _StatefulIngestor()
            updater = _updater(store, root)
            updater.run(force=True)
            if step == "add":
                _write(root, {"util.js": JS_UTIL})
                changed, deleted, final = (
                    ["util.js"],
                    [],
                    {**python_side, "util.js": JS_UTIL},
                )
            else:
                (root / "util.js").unlink()
                changed, deleted, final = [], ["util.js"], python_side
            if fresh_updater:
                updater = _updater(store, root)
            updater.reingest(changed, deleted=deleted)
            assert _snapshot(store, root) == _clean(case_dir, final)
            expected = "proj.util.py.helper" if step == "add" else "proj.util.helper"
            assert ("app.py:proj.app.run", f"util.py:{expected}") in _edges(
                store, cs.RelationshipType.CALLS
            )

    # Buffered store keeps added sibling's own calls across both cross- and same-language pairs.
    for idx, (base, added, call) in enumerate(
        (
            (
                {"util.py": PY_UTIL},
                ("util.js", JS_UTIL),
                ("proj.util.js.helper", "proj.util.js.jsHelper"),
            ),
            (
                {"util.h": "static inline int twice(int a) { return a * 2; }\n"},
                (
                    "util.c",
                    '#include "util.h"\n'
                    "static int helper(int a) { return twice(a); }\n"
                    "int add(int a, int b) { return helper(a) + b; }\n",
                ),
                ("proj.util.add", "proj.util.helper"),
            ),
        )
    ):
        root = tmp_path / f"buf_{idx}" / "proj"
        _write(root, base)
        store = _BufferingStore()
        _index(store, root, force=True)
        _write(root, dict([added]))
        _bump(root, added[0])
        _index(store, root, force=False)
        calls = {
            (str(fv), str(tv)) for (_fl, fv, r, _tl, tv) in store.edges if r == "CALLS"
        }
        assert call in calls

        fresh = _BufferingStore()
        clean_root = tmp_path / f"buf_clean_{idx}" / "proj"
        _write(clean_root, {**base, added[0]: added[1]})
        _index(fresh, clean_root, force=True)
        clean_calls = {
            (str(fv), str(tv)) for (_fl, fv, r, _tl, tv) in fresh.edges if r == "CALLS"
        }
        assert calls == clean_calls


def test_lone_same_language_init_and_unindexed_siblings(tmp_path: Path) -> None:
    # Lone files stay bare.
    for idx, (name, text) in enumerate((("util.py", PY_UTIL), ("util.js", JS_UTIL))):
        root = tmp_path / f"lone_{idx}" / "proj"
        _write(root, {name: text})
        store = _StatefulIngestor()
        _index(store, root, force=True)
        assert _module_qns(store) == {name: "proj.util"}
        assert "proj.util.helper" in _names_by_path(store)

    # Same-language pairs keep the first-walked rule.
    for idx, (files, expected) in enumerate(
        (
            (
                {"util.py": PY_UTIL, "util/__init__.py": "def pkg():\n    return 0\n"},
                {"util.py": "proj.util", "util/__init__.py": "proj.util.py"},
            ),
            (
                {
                    "util.h": "int util(void);\n",
                    "util.c": "int util(void) { return 1; }\n",
                },
                {"util.c": "proj.util", "util.h": "proj.util.h"},
            ),
            (
                {"util.js": JS_UTIL, "util.ts": TS_UTIL},
                {"util.js": "proj.util", "util.ts": "proj.util.ts"},
            ),
        )
    ):
        root = tmp_path / f"same_{idx}" / "proj"
        _write(root, files)
        store = _StatefulIngestor()
        _index(store, root, force=True)
        assert _module_qns(store) == expected

    # Package __init__.py / __init__.pyi does not collide with __init__.js.
    for init in ("__init__.py", "__init__.pyi"):
        root = tmp_path / f"init_{init}" / "proj"
        _write(
            root, {f"pkg/{init}": "def f() -> int: ...\n", "pkg/__init__.js": JS_UTIL}
        )
        store = _StatefulIngestor()
        _index(store, root, force=True)
        assert _module_qns(store) == {
            f"pkg/{init}": "proj.pkg",
            "pkg/__init__.js": "proj.pkg.__init__",
        }

    # Non-source or excluded sibling renames nothing.
    for idx, (sibling, exclude) in enumerate(
        (
            (("util.md", "# util\n"), None),
            (("util.js", JS_UTIL), frozenset({"util.js"})),
        )
    ):
        root = tmp_path / f"unidx_{idx}" / "proj"
        _write(root, {"util.py": PY_UTIL, sibling[0]: sibling[1]})
        store = _StatefulIngestor()
        _index(store, root, force=True, exclude=exclude)
        assert _module_qns(store).get("util.py") == "proj.util"


JS_PKG_APP = (
    "const { helper } = require('./pkg');\nfunction go() {\n  return helper();\n}\n"
)


def test_directory_imports_reach_own_language_index_only(tmp_path: Path) -> None:
    for idx, others in enumerate(
        (
            {"pkg.py": PY_UTIL},
            {"pkg/__init__.py": PY_UTIL},
            {"pkg/index.py": PY_UTIL},
            {"pkg/helper.py": PY_UTIL},
        )
    ):
        root = tmp_path / f"dir_{idx}" / "proj"
        _write(root, {"pkg/index.js": JS_UTIL, "main.js": JS_PKG_APP, **others})
        store = _StatefulIngestor()
        _index(store, root, force=True)
        index_qn = _module_qns(store)["pkg/index.js"]
        assert ("main.js:proj.main", f"pkg/index.js:{index_qn}") in _edges(
            store, cs.RelationshipType.IMPORTS
        )
        calls = {
            dst
            for src, dst in _edges(store, cs.RelationshipType.CALLS)
            if src == "main.js:proj.main.go"
        }
        assert calls == {f"pkg/index.js:{index_qn}.helper"}

    # Another language's index stem (`init.js`) is not a Node entry point.
    non_entry = tmp_path / "non_entry" / "proj"
    _write(
        non_entry, {"pkg.py": PY_UTIL, "pkg/init.js": JS_UTIL, "main.js": JS_PKG_APP}
    )
    store = _StatefulIngestor()
    _index(store, non_entry, force=True)
    for rel in (cs.RelationshipType.IMPORTS, cs.RelationshipType.CALLS):
        assert not [e for e in _edges(store, rel) if e[0].startswith("main.js:")], rel


def test_exports_and_directory_imports_with_colliding_names(tmp_path: Path) -> None:
    # Exporting `helper` from `util.js` stays with the exporter even beside
    # `util/helper/index.{js,py}` or `util/helper.py`.
    for idx, (exporter, target) in enumerate(
        (
            ({"util.js": JS_UTIL}, "util.js:proj.util.helper"),
            (
                {
                    "util.js": "export { helper } from './impl';\n",
                    "impl.js": "export function helper() {\n  return 6;\n}\n",
                },
                "impl.js:proj.impl.helper",
            ),
            (
                {
                    "util.js": (
                        "function impl() {\n  return 8;\n}\n"
                        "module.exports = { helper: impl };\n"
                    ),
                    "util/helper.py": PY_UTIL,
                },
                "util.js:proj.util.impl",
            ),
        )
    ):
        root = tmp_path / f"exp_{idx}" / "proj"
        _write(
            root,
            {
                **exporter,
                "util/helper/index.js": (
                    "module.exports = function other() {\n  return 7;\n};\n"
                ),
                "util/helper/index.py": PY_UTIL,
                "main.js": (
                    "import { helper } from './util';\n"
                    "export function go() {\n  return helper();\n}\n"
                ),
            },
        )
        store = _StatefulIngestor()
        _index(store, root, force=True)
        assert ("main.js:proj.main", "util.js:proj.util") in _edges(
            store, cs.RelationshipType.IMPORTS
        )
        calls = {
            dst
            for src, dst in _edges(store, cs.RelationshipType.CALLS)
            if src == "main.js:proj.main.go"
        }
        assert calls == {target}

    # Importing `./util/helper` directly reaches the directory index.
    for idx, importer in enumerate(
        (
            "const { other } = require('./util/helper');\nfunction go() {\n  return other();\n}\n",
            "const m = require('./util/helper');\nfunction go() {\n  return m.other();\n}\n",
        )
    ):
        root = tmp_path / f"dirimp_{idx}" / "proj"
        _write(
            root,
            {
                "util.js": JS_UTIL,
                "util/helper/index.js": (
                    "function other() {\n  return 5;\n}\nmodule.exports = { other };\n"
                ),
                "util/helper/index.py": PY_UTIL,
                "main.js": importer,
            },
        )
        store = _StatefulIngestor()
        _index(store, root, force=True)
        index_qn = _module_qns(store)["util/helper/index.js"]
        assert ("main.js:proj.main", f"util/helper/index.js:{index_qn}") in _edges(
            store, cs.RelationshipType.IMPORTS
        )
        assert (
            "main.js:proj.main.go",
            f"util/helper/index.js:{index_qn}.other",
        ) in _edges(store, cs.RelationshipType.CALLS)

    # Function export stays with JS exporter even when `util/helper.py` shares the qn.
    sub_root = tmp_path / "sub_collide" / "proj"
    _write(sub_root, {"util.js": JS_UTIL, "util/helper.py": PY_UTIL, "main.js": JS_APP})
    store = _StatefulIngestor()
    _index(store, sub_root, force=True)
    targets = {
        (str(rel), str(label), str(qn))
        for (_fl, src, rel, label, qn) in store.edges
        if str(src) in ("proj.main", "proj.main.go")
        and rel in (cs.RelationshipType.IMPORTS, cs.RelationshipType.CALLS)
    }
    assert targets == {
        (cs.RelationshipType.IMPORTS, cs.NodeLabel.MODULE.value, "proj.util"),
        (cs.RelationshipType.CALLS, cs.NodeLabel.FUNCTION.value, "proj.util.helper"),
    }
