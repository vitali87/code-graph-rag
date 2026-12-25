"""Incremental interface-skip optimization and soundness invariants (#2531)."""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path

import pytest

from codebase_rag import constants as cs
from codebase_rag.capture import CaptureSelection, resolve_capture
from codebase_rag.checkout_state import state_file
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.parser_loader import load_parsers
from codebase_rag.types_defs import PropertyValue, ResultRow
from evals.cgr_graph import _StatefulIngestor

PROJECT = "proj"

PY_CORE = """class Base:
    def run(self) -> int:
        return 1


class Widget(Base):
    def size(self) -> int:
        return 2


class Gadget(Base):
    def size(self) -> int:
        return 3

    def spin(self) -> int:
        return 4


def make() -> Widget:
    return Widget()


def build():
    return Widget()


def helper(x: int) -> int:
    y = x + 1
    return y + 1


def log_event(name):
    message = "event " + name
    print(message)


__all__ = ["Base", "Widget", "Gadget", "make", "build", "helper", "log_event"]
"""

PYTHON: dict[str, str] = {
    "pkg/__init__.py": "",
    "pkg/core.py": PY_CORE,
    "pkg/a.py": (
        "from pkg.core import helper, log_event\n\n\n"
        "def use_a():\n    log_event('a')\n    return helper(1)\n"
    ),
    "pkg/b.py": (
        "from pkg.core import build, make\n\n\n"
        "def use_make():\n    return make().size()\n\n\n"
        "def use_run():\n    return make().run()\n\n\n"
        "def use_build():\n    return build().size()\n"
    ),
    "pkg/c.py": (
        "from pkg.core import Base\n\n\n"
        "class Impl(Base):\n    def run(self) -> int:\n        return 3\n"
    ),
    "pkg/star.py": (
        "from pkg.core import *\n\n\ndef use_star():\n    return helper(2)\n"
    ),
    "main.py": "from pkg.a import use_a\n\n\ndef main():\n    return use_a()\n",
}
PY_TARGET = "pkg/core.py"
PY_CALLERS = {"pkg/a.py", "pkg/b.py", "pkg/c.py", "pkg/star.py"}

JAVA_FACTORY = """package com.acme;

public class Factory {
    public static Shape make() {
        return new Circle();
    }

    public static int twice(int x) {
        int y = x * 2;
        return y;
    }

    public static void log(String message) {
        System.out.println(message);
    }
}
"""

JAVA: dict[str, str] = {
    "src/com/acme/Shape.java": (
        "package com.acme;\n\npublic class Shape {\n"
        "    public int area() { return 0; }\n"
        "    public int perimeter() { return 1; }\n}\n"
    ),
    "src/com/acme/Circle.java": (
        "package com.acme;\n\npublic class Circle extends Shape {\n"
        "    public int area() { return 3; }\n}\n"
    ),
    "src/com/acme/Square.java": (
        "package com.acme;\n\npublic class Square {\n"
        "    public int area() { return 4; }\n"
        "    public int perimeter() { return 5; }\n}\n"
    ),
    "src/com/acme/Factory.java": JAVA_FACTORY,
    "src/com/acme/App.java": (
        "package com.acme;\n\npublic class App {\n"
        "    public int run() {\n"
        '        Factory.log("run");\n'
        "        return Factory.make().area() + Factory.twice(2);\n"
        "    }\n}\n"
    ),
    "src/com/acme/Report.java": (
        "package com.acme;\n\npublic class Report {\n"
        "    public int total() { return Factory.twice(3); }\n}\n"
    ),
    "src/com/acme/Wheel.java": (
        "package com.acme;\n\npublic class Wheel extends Circle {\n"
        "    public int perimeter() { return 6; }\n}\n"
    ),
}
JAVA_TARGET = "src/com/acme/Factory.java"

TS_UTIL = """export function helper(x: number): number {
  const y = x + 1;
  return y;
}

export function logEvent(name: string): void {
  const message = "event " + name;
  console.log(message);
}
"""

TYPESCRIPT: dict[str, str] = {
    "src/util.ts": TS_UTIL,
    "src/app.ts": (
        "import { helper, logEvent } from './util';\n\n"
        "export function run(): number {\n  logEvent('run');\n  return helper(1);\n}\n"
    ),
    "src/other.ts": (
        "import { helper } from './util';\n\n"
        "export function twice(): number {\n  return helper(2) * 2;\n}\n"
    ),
}
TS_TARGET = "src/util.ts"

Snapshot = tuple[frozenset[tuple[str, ...]], frozenset[tuple[str, ...]]]
Edit = Callable[[str], str]


def _freeze(value: PropertyValue) -> str:
    if isinstance(value, list | tuple):
        return repr(sorted(str(item) for item in value))
    return repr(value)


def _snapshot(store: _StatefulIngestor) -> Snapshot:
    nodes = frozenset(
        (str(label), str(uid))
        + tuple(
            sorted(
                f"{key}={_freeze(value)}"
                for key, value in (props or {}).items()
                if key != cs.KEY_LAST_SYNCED_AT
            )
        )
        for (label, uid), props in store.nodes.items()
    )
    edges = frozenset(
        (str(fl), str(fv), str(rel), str(tl), str(tv), repr(site))
        + tuple(sorted(f"{k}={_freeze(v)}" for k, v in store.props_for(e).items()))
        for e in store.keyed_edges
        for (fl, fv, rel, tl, tv, site) in [e]
    )
    return nodes, edges


def _diff(actual: Snapshot, expected: Snapshot) -> str:
    lines = []
    for kind, got, want in (
        ("node", actual[0], expected[0]),
        ("edge", actual[1], expected[1]),
    ):
        lines.extend(f"extra {kind}: {item}" for item in sorted(got - want))
        lines.extend(f"missing {kind}: {item}" for item in sorted(want - got))
    return "\n".join(lines)


def _updater(
    store: _StatefulIngestor, root: Path, capture: CaptureSelection | None = None
) -> GraphUpdater:
    parsers, queries = load_parsers()
    return GraphUpdater(
        ingestor=store,
        repo_path=root,
        parsers=parsers,
        queries=queries,
        project_name=PROJECT,
        capture=capture,
    )


def _materialise(root: Path, files: dict[str, str]) -> None:
    for rel, text in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")


def _edit_after_cache(root: Path, edits: dict[str, str]) -> None:
    cache_mtime = state_file(root, cs.HASH_CACHE_FILENAME).stat().st_mtime
    for rel, text in edits.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        for touched in (path, path.parent):
            os.utime(touched, (cache_mtime + 1, cache_mtime + 1))


def _clean(root: Path, capture: CaptureSelection | None = None) -> Snapshot:
    store = _StatefulIngestor()
    _updater(store, root, capture).run(force=True)
    return _snapshot(store)


def _sync(
    root: Path,
    files: dict[str, str],
    edits: dict[str, str],
    capture: CaptureSelection | None = None,
) -> tuple[set[str], Snapshot]:
    _materialise(root, files)
    store = _StatefulIngestor()
    _updater(store, root, capture).run(force=True)
    _edit_after_cache(root, edits)
    updater = _updater(store, root, capture)
    updater.run()
    return set(updater._reparsed_file_keys), _snapshot(store)


def _replace(old: str, new: str) -> Edit:
    def apply(source: str) -> str:
        assert old in source, f"fixture lost {old!r}"
        return source.replace(old, new, 1)

    return apply


def _calls(snapshot: Snapshot, caller: str) -> set[str]:
    return {
        edge[4]
        for edge in snapshot[1]
        if edge[1] == caller and edge[2] == cs.RelationshipType.CALLS.value
    }


def _comment(source: str) -> str:
    return source + "# note\n"


def _none_stable(_updater: GraphUpdater, _sources: object) -> dict[str, str]:
    return {}


PY_MAKE_GADGET = _replace(
    "def make() -> Widget:\n    return Widget()",
    "def make() -> Gadget:\n    return Gadget()",
)

CHAIN: dict[str, str] = {
    "models.py": (
        "class A:\n    def method(self) -> int:\n        return 1\n\n\n"
        "class B:\n    def method(self) -> int:\n        return 2\n"
    ),
    "factory.py": "from models import A, B\n\n\ndef build():\n    return A()\n",
    "wrapper.py": "from factory import build\n\n\ndef make():\n    return build()\n",
    "user.py": "from wrapper import make\n\n\ndef use():\n    return make().method()\n",
    "other.py": "def alone():\n    return 3\n",
}


def test_unseen_edits_skip_callers_in_sync_and_reingest(tmp_path: Path) -> None:
    unseen = [
        ("py-header", PYTHON, PY_TARGET, lambda s: "# header\n" + s),
        (
            "py-body",
            PYTHON,
            PY_TARGET,
            _replace(
                "    y = x + 1\n    return y + 1\n",
                '    """Add."""\n    y = x * 2\n    return y + 2 - x\n',
            ),
        ),
        (
            "java-body",
            JAVA,
            JAVA_TARGET,
            _replace(
                "int y = x * 2;\n        return y;",
                "int y = x << 1;\n        return y;",
            ),
        ),
        (
            "ts-body",
            TYPESCRIPT,
            TS_TARGET,
            _replace(
                'const message = "event " + name;',
                "const message = `event: ${name}`;",
            ),
        ),
    ]
    for idx, (label, files, target, edit) in enumerate(unseen):
        root = tmp_path / f"u{idx}" / PROJECT
        reparsed, synced = _sync(root, files, {target: edit(files[target])})
        assert reparsed == {target}, label
        clean = _clean(root)
        assert synced == clean, f"{label}:\n{_diff(synced, clean)}"

    for fresh in (False, True):
        root = tmp_path / f"reingest_unseen_{fresh}" / PROJECT
        _materialise(root, PYTHON)
        store = _StatefulIngestor()
        updater = _updater(store, root)
        updater.run(force=True)
        (root / PY_TARGET).write_text(PY_CORE + "# trailing\n", encoding="utf-8")
        if fresh:
            updater = _updater(store, root)
        report = updater.reingest([PY_TARGET])
        assert report.reparsed == (PY_TARGET,)
        assert report.affected == ()
        clean = _clean(root)
        assert _snapshot(store) == clean, _diff(_snapshot(store), clean)


def test_external_module_path_uses_the_module_not_the_last_import(
    tmp_path: Path,
) -> None:
    files = {
        "a.py": "from functools import update_wrapper\n",
        "z.py": "from functools import partial\n",
    }
    module = (cs.NodeLabel.EXTERNAL_MODULE, "functools")
    _materialise(tmp_path, files)
    store = _StatefulIngestor()
    _updater(store, tmp_path).run(force=True)
    before = store.nodes[module][cs.KEY_PATH]

    _edit_after_cache(tmp_path, {"a.py": files["a.py"] + "# Just a comment.\n"})
    _updater(store, tmp_path).reingest(["a.py"])

    assert store.nodes[module][cs.KEY_PATH] == before
    assert before == "functools"
    actual = _snapshot(store)
    expected = _clean(tmp_path)
    assert actual == expected, _diff(actual, expected)


def test_seen_interface_edits_reparse_callers_across_languages(tmp_path: Path) -> None:
    reexport_helper = "def helper(x: int) -> int:\n    y = x + 1\n    return y + 1\n"
    cases: list[tuple[str, dict[str, str], dict[str, Edit], str | None]] = [
        (
            "py-rename",
            PYTHON,
            {PY_TARGET: _replace("def helper(", "def helper2(")},
            None,
        ),
        (
            "py-params",
            PYTHON,
            {
                PY_TARGET: _replace(
                    "def helper(x: int)", "def helper(x: int, z: int = 0)"
                )
            },
            None,
        ),
        (
            "py-return-ann",
            PYTHON,
            {PY_TARGET: PY_MAKE_GADGET},
            "proj.pkg.core.Gadget.size",
        ),
        (
            "py-inferred-ret",
            PYTHON,
            {
                PY_TARGET: _replace(
                    "def build():\n    return Widget()",
                    "def build():\n    return Gadget()",
                )
            },
            "proj.pkg.core.Gadget.size",
        ),
        (
            "py-add-method",
            PYTHON,
            {
                PY_TARGET: _replace(
                    "    def size(self) -> int:\n        return 2\n",
                    "    def size(self) -> int:\n        return 2\n\n    def run(self) -> int:\n        return 5\n",
                )
            },
            "proj.pkg.core.Widget.run",
        ),
        (
            "py-base",
            PYTHON,
            {PY_TARGET: _replace("class Widget(Base):", "class Widget(Gadget):")},
            "proj.pkg.core.Gadget.size",
        ),
        (
            "py-all",
            PYTHON,
            {PY_TARGET: _replace('"make", "build", "helper",', '"make", "build",')},
            None,
        ),
        (
            "py-move",
            PYTHON,
            {
                PY_TARGET: lambda s: (
                    "from pkg.helpers import helper\n\n\n"
                    + s.replace(reexport_helper, "")
                ),
                "pkg/helpers.py": lambda _: reexport_helper,
            },
            "proj.pkg.helpers.helper",
        ),
        (
            "py-overload",
            PYTHON,
            {
                PY_TARGET: lambda s: (
                    "from typing import overload\n\n\n"
                    + s.replace(
                        "def helper(x: int) -> int:\n",
                        "@overload\ndef helper(x: int) -> int: ...\n\n\ndef helper(x: int) -> int:\n",
                    )
                )
            },
            None,
        ),
        (
            "java-ret",
            JAVA,
            {
                JAVA_TARGET: _replace(
                    "public static Shape make()", "public static Square make()"
                )
            },
            "proj.src.com.acme.Square.Square.area()",
        ),
        (
            "java-base",
            JAVA,
            {"src/com/acme/Circle.java": _replace("extends Shape", "extends Square")},
            "proj.src.com.acme.Square.Square.perimeter()",
        ),
        (
            "ts-rename",
            TYPESCRIPT,
            {TS_TARGET: lambda s: s.replace("function helper(", "function helper2(")},
            None,
        ),
    ]
    for idx, (label, files, edits, new_callee) in enumerate(cases):
        root = tmp_path / f"s{idx}" / PROJECT
        reparsed, synced = _sync(
            root, files, {rel: fn(files.get(rel, "")) for rel, fn in edits.items()}
        )
        assert reparsed - set(edits), label
        clean = _clean(root)
        assert synced == clean, f"{label}:\n{_diff(synced, clean)}"
        if new_callee is not None:
            assert any(edge[4] == new_callee for edge in clean[1]), label

    for idx, (fresh, edit) in enumerate(
        [
            (False, _replace("def helper(", "def helper2(")),
            (True, PY_MAKE_GADGET),
        ]
    ):
        root = tmp_path / f"reingest_seen_{idx}" / PROJECT
        _materialise(root, PYTHON)
        store = _StatefulIngestor()
        updater = _updater(store, root)
        updater.run(force=True)
        (root / PY_TARGET).write_text(edit(PY_CORE), encoding="utf-8")
        if fresh:
            updater = _updater(store, root)
        report = updater.reingest([PY_TARGET])
        assert set(report.affected) == PY_CALLERS
        clean = _clean(root)
        assert _snapshot(store) == clean, _diff(_snapshot(store), clean)


def test_reingest_race_line_twin_callback_arg_and_opt_in_capture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Save racing between interface check and parse.
    r_race = tmp_path / "race" / PROJECT
    _materialise(r_race, PYTHON)
    store = _StatefulIngestor()
    updater = _updater(store, r_race)
    updater.run(force=True)
    target = r_race / PY_TARGET
    target.write_text(PY_CORE + "# note\n", encoding="utf-8")
    orig_capture = updater._capture_inbound_edges

    def save_then_capture(keys: list[str]) -> list[ResultRow]:
        target.write_text(PY_MAKE_GADGET(PY_CORE), encoding="utf-8")
        return orig_capture(keys)

    monkeypatch.setattr(updater, "_capture_inbound_edges", save_then_capture)
    assert updater.reingest([PY_TARGET]).affected == ()
    report = _updater(store, r_race).reingest([PY_TARGET])
    assert "pkg/b.py" in report.affected
    clean = _clean(r_race)
    assert "proj.pkg.core.Gadget.size" in _calls(clean, "proj.pkg.b.use_make")
    assert _snapshot(store) == clean, _diff(_snapshot(store), clean)

    # Line-named Python twin reparses callers when line numbers shift.
    twins = {
        "twins.py": (
            "import sys\n\nif sys.platform == 'win32':\n    def pick():\n        return 1\n"
            "else:\n    def pick():\n        return 2\n"
        ),
        "user.py": "from twins import pick\n\n\ndef use():\n    return pick()\n",
    }
    r_twin = tmp_path / "twin" / PROJECT
    rep, synced = _sync(r_twin, twins, {"twins.py": "# header\n" + twins["twins.py"]})
    assert "user.py" in rep
    assert synced == _clean(r_twin)

    # Caller passing callable into edited file is reparsed.
    cb_files = {
        "runner.py": "def run(callback):\n    callback()\n",
        "user.py": "from runner import run\n\n\ndef on_done():\n    return 1\n\n\ndef go():\n    run(on_done)\n",
    }
    r_cb = tmp_path / "cb" / PROJECT
    rep_cb, synced_cb = _sync(
        r_cb, cb_files, {"runner.py": cb_files["runner.py"] + "# c\n"}
    )
    assert "user.py" in rep_cb
    clean_cb = _clean(r_cb)
    assert "proj.user.on_done" in _calls(clean_cb, "proj.runner.run")
    assert synced_cb == clean_cb

    # Opt-in capture group reparses every caller.
    capture = resolve_capture([cs.CaptureGroup.PARAMETERS.value])
    r_cap = tmp_path / "cap" / PROJECT
    rep_cap, synced_cap = _sync(
        r_cap, PYTHON, {PY_TARGET: PY_CORE + "# note\n"}, capture=capture
    )
    assert rep_cap == {PY_TARGET, *PY_CALLERS}
    assert synced_cap == _clean(r_cap, capture)


def test_dependency_chains_and_woken_files_propagate_to_callers(tmp_path: Path) -> None:
    factory_b = _replace("return A()", "return B()")
    two_level = {
        **CHAIN,
        "wrapper2.py": "from wrapper import make\n\n\ndef make2():\n    return make()\n",
        "user2.py": "from wrapper2 import make2\n\n\ndef use2():\n    return make2().method()\n",
    }
    r_chain = tmp_path / "chain" / PROJECT
    rep, synced = _sync(
        r_chain,
        two_level,
        {
            "factory.py": factory_b(two_level["factory.py"]),
            "wrapper.py": _comment(two_level["wrapper.py"]),
            "wrapper2.py": _comment(two_level["wrapper2.py"]),
        },
    )
    assert {"user.py", "user2.py"} <= rep
    clean = _clean(r_chain)
    assert "proj.models.B.method" in _calls(clean, "proj.user2.use2")
    assert synced == clean, _diff(synced, clean)

    # Scoped reingest of stable wrapper + changed factory.
    r_sc = tmp_path / "chain_sc" / PROJECT
    _materialise(r_sc, CHAIN)
    store = _StatefulIngestor()
    _updater(store, r_sc).run(force=True)
    (r_sc / "factory.py").write_text(factory_b(CHAIN["factory.py"]), encoding="utf-8")
    (r_sc / "wrapper.py").write_text(_comment(CHAIN["wrapper.py"]), encoding="utf-8")
    assert (
        "user.py"
        in _updater(store, r_sc).reingest(["factory.py", "wrapper.py"]).affected
    )
    assert _snapshot(store) == _clean(r_sc)

    # Stable files keep callers when dependencies did not move.
    for idx, (edits, only) in enumerate(
        [
            (
                {
                    "factory.py": _comment(CHAIN["factory.py"]),
                    "wrapper.py": _comment(CHAIN["wrapper.py"]),
                },
                {"factory.py", "wrapper.py"},
            ),
            (
                {
                    "wrapper.py": _comment(CHAIN["wrapper.py"]),
                    "other.py": _replace("def alone(", "def alone2(")(
                        CHAIN["other.py"]
                    ),
                },
                {"wrapper.py", "other.py"},
            ),
        ]
    ):
        r_st = tmp_path / f"st{idx}" / PROJECT
        rep_st, synced_st = _sync(r_st, CHAIN, edits)
        assert rep_st == only
        assert synced_st == _clean(r_st)

    # Woken by added file (sync, reingest, and unrelated stable isolation).
    waiting = {
        **{k: v for k, v in CHAIN.items() if k != "factory.py"},
        "other_user.py": "from other import alone\n\n\ndef use_alone():\n    return alone()\n",
    }
    r_wake = tmp_path / "wake" / PROJECT
    rep_w, synced_w = _sync(
        r_wake,
        waiting,
        {"factory.py": CHAIN["factory.py"], "other.py": _comment(CHAIN["other.py"])},
    )
    assert rep_w == {"factory.py", "other.py", "wrapper.py", "user.py"}
    assert synced_w == _clean(r_wake)

    r_wsc = tmp_path / "wake_sc" / PROJECT
    _materialise(r_wsc, waiting)
    store_w = _StatefulIngestor()
    _updater(store_w, r_wsc).run(force=True)
    (r_wsc / "factory.py").write_text(CHAIN["factory.py"], encoding="utf-8")
    assert "user.py" in _updater(store_w, r_wsc).reingest(["factory.py"]).affected
    assert _snapshot(store_w) == _clean(r_wsc)


def test_constructor_callable_field_bindings_sync_and_reingest(tmp_path: Path) -> None:
    spec_src = (
        "class Spec:\n    def __init__(self, handler, retries=0):\n"
        "        self.handler = handler\n        self.retries = retries\n\n\n"
        "def a():\n    return 1\n\n\ndef b():\n    return 2\n\n\n"
        "def setup():\n    spec = Spec(handler=a, retries=3)\n"
        '    total = 1 + 2\n    print("ready", total, spec)\n'
    )
    kw_files = {
        "spec.py": spec_src,
        "user.py": "from spec import Spec\n\n\ndef run(spec: Spec):\n    return spec.handler()\n",
    }
    pos_files = {**kw_files, "spec.py": spec_src.replace("Spec(handler=a,", "Spec(a,")}

    for idx, (files, edit) in enumerate(
        [
            (kw_files, _replace("handler=a", "handler=b")),
            (pos_files, _replace("Spec(a,", "Spec(b,")),
        ]
    ):
        root = tmp_path / f"f{idx}" / PROJECT
        rep, synced = _sync(root, files, {"spec.py": edit(files["spec.py"])})
        assert "user.py" in rep
        clean = _clean(root)
        assert "proj.spec.b" in _calls(clean, "proj.user.run")
        assert synced == clean

    # Unseen edits (log string, literal arg) keep callers in sync & reingest.
    for idx, edit in enumerate(
        [_replace('"ready"', '"set up"'), _replace("retries=3", "retries=4")]
    ):
        root = tmp_path / f"fu{idx}" / PROJECT
        rep, synced = _sync(root, kw_files, {"spec.py": edit(spec_src)})
        assert rep == {"spec.py"}
        assert synced == _clean(root)

    r_sc = tmp_path / "f_sc" / PROJECT
    _materialise(r_sc, kw_files)
    store = _StatefulIngestor()
    _updater(store, r_sc).run(force=True)
    (r_sc / "spec.py").write_text(
        _replace('"ready"', '"set up"')(spec_src), encoding="utf-8"
    )
    assert _updater(store, r_sc).reingest(["spec.py"]).affected == ()
    (r_sc / "spec.py").write_text(
        _replace("handler=a", "handler=b")(spec_src), encoding="utf-8"
    )
    assert "user.py" in _updater(store, r_sc).reingest(["spec.py"]).affected
    assert _snapshot(store) == _clean(r_sc)


def test_forwarded_callables_and_symbol_installations_reparse_holders(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    py_flow = {
        "runner.py": "def run(callback):\n    callback()\n",
        "relay.py": (
            "from runner import run\n\n\ndef relay(cb):\n    run(cb)\n\n\n"
            "class Relay:\n    def relay(self, cb):\n        run(cb)\n\n\n"
            "class Quiet:\n    def relay(self, cb):\n        return 0\n"
        ),
        "app.py": (
            "from relay import Quiet, Relay, relay\n\n\n"
            "def a():\n    return 1\n\n\ndef b():\n    return 2\n\n\n"
            "def go():\n    relay(a)\n\n\n"
            "def go_typed():\n    r = Relay()\n    r.relay(b)\n"
        ),
    }
    ts_app = (
        "import { relay, Relay, Quiet } from './relay';\n\n"
        "export function a(): number {\n  return 1;\n}\n\n"
        "export function b(): number {\n  return 2;\n}\n\n"
        "export function go(): void {\n  relay(a);\n}\n\n"
        "export function goTyped(): void {\n  const r = new Relay();\n  r.relay(b);\n}\n"
    )
    ts_flow = {
        "src/runner.ts": "export function run(callback: () => number): void {\n  callback();\n}\n",
        "src/relay.ts": (
            "import { run } from './runner';\n\n"
            "export function relay(cb: () => number): void {\n  run(cb);\n}\n\n"
            "export class Relay {\n  relay(cb: () => number): void {\n    run(cb);\n  }\n}\n\n"
            "export class Quiet {\n  relay(cb: () => number): void {\n    console.log(cb);\n  }\n}\n"
        ),
        "src/app.ts": ts_app,
    }
    for idx, (files, target, edit, holder) in enumerate(
        [
            (py_flow, "app.py", _replace("relay(a)", "relay(b)"), "runner.py"),
            (
                py_flow,
                "app.py",
                _replace("    relay(a)\n", "    a = 1\n    relay(a)\n"),
                "runner.py",
            ),
            (py_flow, "app.py", _replace("r = Relay()", "r = Quiet()"), "runner.py"),
            (ts_flow, "src/app.ts", _replace("relay(a)", "relay(b)"), "src/runner.ts"),
            (
                {
                    **ts_flow,
                    "src/app.ts": ts_app.replace("relay(a)", "relay(a.bind(null))"),
                },
                "src/app.ts",
                _replace("relay(a.bind(null))", "relay(b.bind(null))"),
                "src/runner.ts",
            ),
            (
                ts_flow,
                "src/app.ts",
                _replace("new Relay()", "new Quiet()"),
                "src/runner.ts",
            ),
        ]
    ):
        root = tmp_path / f"fl{idx}" / PROJECT
        edits = {target: edit(files[target])}
        with monkeypatch.context() as mp:
            mp.setattr(GraphUpdater, "_interface_stable_modules", _none_stable)
            _, baseline = _sync(root, files, edits)
        rep, synced = _sync(root, files, edits)
        assert holder in rep, _diff(synced, baseline)
        assert synced == baseline, _diff(synced, baseline)

    # Same forwarded callables keep callers.
    r_same = tmp_path / "ts_same" / PROJECT
    rep_s, synced_s = _sync(
        r_same,
        ts_flow,
        {
            "src/app.ts": _replace(
                "  relay(a);\n", "  console.log('go');\n  relay(a);\n"
            )(ts_app)
        },
    )
    assert rep_s == {"src/app.ts"}
    assert synced_s == _clean(r_same)

    # TS symbol-keyed installation (via local & in-place).
    sym_app = (
        "export const kImpl = Symbol('impl');\n\n"
        "export class Impl {\n  work(): number {\n    return 1;\n  }\n}\n\n"
        "export class Other {\n  work(): number {\n    return 2;\n  }\n}\n\n"
        "export function install(): void {\n"
        "  const impl = new Impl();\n  const host = { [kImpl]: impl };\n  console.log(host);\n}\n"
    )
    sym_base = {
        "src/app.ts": sym_app,
        "src/user.ts": "import { kImpl } from './app';\n\nexport function use(recv: any): void {\n  recv[kImpl].work();\n}\n",
    }
    sym_inline = {
        **sym_base,
        "src/app.ts": sym_app.replace(
            "  const impl = new Impl();\n  const host = { [kImpl]: impl };\n",
            "  const host = { [kImpl]: new Impl() };\n",
        ),
    }
    for idx, files in enumerate((sym_base, sym_inline)):
        root = tmp_path / f"sym{idx}" / PROJECT
        rep_sym, synced_sym = _sync(
            root,
            files,
            {"src/app.ts": _replace("new Impl()", "new Other()")(files["src/app.ts"])},
        )
        assert "src/user.ts" in rep_sym
        clean = _clean(root)
        assert "proj.src.app.Other.work" in _calls(clean, "proj.src.user.use")
        assert synced_sym == clean


def test_go_receiver_returned_method_and_flow_seeded_callbacks(tmp_path: Path) -> None:
    go_files = {
        "go.mod": "module example.com/proj\n\ngo 1.21\n",
        "pkg/types.go": "package pkg\n\ntype T struct{}\n",
        "pkg/methods.go": "package pkg\n\nfunc (t T) M() int {\n\treturn 1\n}\n",
        "pkg/use.go": "package pkg\n\nfunc Use() int {\n\tvar t T\n\treturn t.M()\n}\n",
    }
    for idx, (edits, removed) in enumerate(
        [
            ({"pkg/types.go": go_files["pkg/types.go"] + "// note\n"}, None),
            ({"pkg/kinds.go": go_files["pkg/types.go"]}, "pkg/types.go"),
        ]
    ):
        root = tmp_path / f"go{idx}" / PROJECT
        _materialise(root, go_files)
        store = _StatefulIngestor()
        updater = _updater(store, root)
        updater.run(force=True)
        _edit_after_cache(root, edits)
        if removed is not None:
            (root / removed).unlink()
        updater.run()
        assert "pkg/use.go" in updater._reparsed_file_keys
        assert _snapshot(store) == _clean(root)

    ret_app = (
        "class A:\n    def run(self, cb):\n        cb()\n\n\n"
        "class B:\n    def run(self, cb):\n        cb()\n\n\n"
        "def on_done():\n    return 1\n\n\n"
        "def make():\n    r = A()\n    return r.run\n"
    )
    ret_inv = {
        "app.py": ret_app,
        "user.py": "from app import make, on_done\n\n\ndef go():\n    x = make()\n    x(on_done)\n",
    }
    ret_non = {
        **ret_inv,
        "app.py": ret_app.replace("        cb()\n", "        return cb\n"),
    }
    to_b = _replace("    r = A()\n", "    r = B()\n")
    for idx, files in enumerate((ret_inv, ret_non)):
        root = tmp_path / f"ret_sync_{idx}" / PROJECT
        rep, synced = _sync(root, files, {"app.py": to_b(files["app.py"])})
        assert "user.py" in rep
        assert synced == _clean(root)
        assert "proj.app.B.run" in _calls(_clean(root), "proj.user.go")

        r_sc = tmp_path / f"ret_reingest_{idx}" / PROJECT
        _materialise(r_sc, files)
        store = _StatefulIngestor()
        _updater(store, r_sc).run(force=True)
        (r_sc / "app.py").write_text(to_b(files["app.py"]), encoding="utf-8")
        assert "user.py" in _updater(store, r_sc).reingest(["app.py"]).affected
        assert _snapshot(store) == _clean(r_sc)

    seeded = {
        "engine.py": "def run(cb):\n    cb()\n\n\ndef on_done():\n    return 1\n",
        "driver.py": "from engine import on_done, run\n\n\ndef go():\n    run(on_done)\n",
    }
    r_seed = tmp_path / "seed_sync" / PROJECT
    rep_sd, synced_sd = _sync(
        r_seed, seeded, {"engine.py": _comment(seeded["engine.py"])}
    )
    assert "driver.py" in rep_sd
    assert synced_sd == _clean(r_seed)
    assert "proj.engine.on_done" in _calls(_clean(r_seed), "proj.engine.run")

    r_seed_sc = tmp_path / "seed_sc" / PROJECT
    _materialise(r_seed_sc, seeded)
    store_sd = _StatefulIngestor()
    _updater(store_sd, r_seed_sc).run(force=True)
    (r_seed_sc / "engine.py").write_text(
        _comment(seeded["engine.py"]), encoding="utf-8"
    )
    assert "driver.py" in _updater(store_sd, r_seed_sc).reingest(["engine.py"]).affected
    assert _snapshot(store_sd) == _clean(r_seed_sc)
