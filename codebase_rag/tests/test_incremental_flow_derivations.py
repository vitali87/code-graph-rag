# Every way the call pass derives a callable-flow edge, or the binding one is
# written from, synced against a fresh index (issue #3781).
#
# A flow edge `run_callback -> handler` starts in the file defining the
# function that invokes its parameter, but is written from records other
# files' walks leave: the call binding the callback, each function
# forwarding it, each factory returning the closure that runs it. The re-parse
# set must hold every file whose record an edge needs whenever the file the
# edge starts in re-parses, and the file the edge starts in whenever a record
# moves. `DERIVATIONS` takes each derivation in the first direction: the edit
# (a utility the edge's source calls changing its signature) re-parses the
# source as a dependent, so only the closure's rules bring the rest in.
# `CALL_SITE_EDITS` takes the second: a call site's edit, which nothing
# depends on, moves the edge.
#
# | derivation | records the edge needs | re-parse rule |
# |---|---|---|
# | parameter invocation, keyword argument, method reference, assignment alias, module-level call, class method, closure invocation, JS bound method and arrow argument (named by its position) | the call site's argument binding | callers of an invoker (`flow_caller_paths`) |
# | forwarding: positional, keyword, through an import alias or a module, in Python, JS/TS, Go and C++ | each forwarder's pass-through | callers of a forwarder |
# | factory return, factory alias, factory chain | each factory's `return make()`, and the alias call | callers of a producer |
# | returned invoker (`return run_callback`) | the getter's return | callers of an invoker: the getter holds a REFERENCES edge to it |
# | closure call (`make()(cb)`, written in the caller's file) | the factories' returns | the factories a re-parsed file's closure calls name (`FlowCallees`) |
# | a call site gaining, changing or losing a callback, directly, through a forwarder or a factory, or by its file's deletion | the edge starts at the receiver | the receivers a new or deleted file, an edited one whose interface fingerprint moved, or an edited Go/C++ file whose call-site fingerprint moved (#3835), hands a function to now (found by name, by the slot it is handed at) or did (by its old edges) |
# | a local handed on (`b = h; run(b)`) bound anew | the same | the receivers an edited file hands a local it assigns, even when its fingerprint held: the fingerprint keeps the argument's text only |
# | decorator, `functools.partial`, higher-order builtin | none: the edge starts at the call site, from its own walk | dependents |
# | attribute store (`Spec(handler=h)`, then `spec.handler()`) | the construction sites' bindings and the class's ctor metadata | per-project flow state records field sites, field calls and ctor metadata (#3835): a re-parsed field call brings in its sites and ctors, and an edited or deleted site/ctor brings in its field calls, sibling sites and ctors |
from __future__ import annotations

import json
import os
from collections.abc import Mapping
from pathlib import Path

import pytest

from codebase_rag import constants as cs
from codebase_rag.checkout_state import state_file
from codebase_rag.graph_updater import GraphUpdater, ReingestAborted, _FileScan
from codebase_rag.tests.test_incremental_interface_skip import (
    PROJECT,
    _clean,
    _diff,
    _materialise,
    _snapshot,
    _updater,
)
from codebase_rag.tests.test_incremental_reparse_scope import (
    _late_flow_sync,
    treesitter_go,  # noqa: F401 -- the fixture, by name
)
from codebase_rag.types_defs import PropertyDict, ResultRow
from evals.cgr_graph import _StatefulIngestor

_LOG = "def log(msg):\n    print(msg)\n"
_JS_LOG = "export function log(msg) {\n  console.log(msg);\n}\n"
_EDIT = {"util.py": _LOG.replace("(msg)", "(msg, level=0)", 1)}
_JS_EDIT = {"util.js": _JS_LOG.replace("(msg)", "(msg, level)", 1)}
_INVOKER = (
    "from util import log\n\n\n"
    "def run_callback(fn):\n"
    '    log("running")\n'
    "    return fn()\n\n\n"
    "def describe():\n"
    '    return "registry"\n'
)
_READER = "from registry import describe\n\n\ndef show():\n    return describe()\n"


def _passer(call: str, preamble: str = "") -> dict[str, str]:
    return {
        "util.py": _LOG,
        "registry.py": _INVOKER,
        "reader.py": _READER,
        "entry.py": (
            f"from registry import run_callback\n{preamble}\n\n"
            "def handler():\n"
            '    return "handled"\n\n\n'
            f"def main():\n    {call}\n"
        ),
    }


def _forwarding(forward: str, header: str = "from registry import run_callback"):
    return {
        "util.py": _LOG,
        "registry.py": _INVOKER,
        "reader.py": _READER,
        "wrap.py": f"{header}\n\n\ndef wrap(cb):\n    {forward}\n",
        "entry.py": (
            "from wrap import wrap\n\n\n"
            "def handler():\n"
            '    return "handled"\n\n\n'
            "def main():\n    return wrap(handler)\n"
        ),
    }


_MAKER = (
    "from util import log\n\n\n"
    "def make():\n"
    '    log("making")\n\n'
    "    def invoke(cb):\n"
    "        return cb()\n\n"
    "    return invoke\n\n\n"
    "def describe():\n"
    '    return "registry"\n'
)


def _factory(call: str) -> dict[str, str]:
    return {
        "util.py": _LOG,
        "registry.py": _MAKER,
        "reader.py": _READER,
        "facade.py": "from registry import make\n\n\ndef factory():\n    return make()\n",
        "entry.py": (
            "from facade import factory\n\n\n"
            "def handler():\n"
            '    return "handled"\n\n\n'
            f"def main():\n    {call}\n"
        ),
    }


_HANDLER = f"{PROJECT}.entry.handler"
_RUN = f"{PROJECT}.registry.run_callback"
_INVOKE = f"{PROJECT}.registry.make.invoke"

# id: (files, edit, the flow edge a fresh index holds, files the sync must
# re-parse beside the edited one)
DERIVATIONS: dict[
    str, tuple[dict[str, str], dict[str, str], tuple[str, str], set[str]]
] = {
    "parameter-invocation": (
        _passer("return run_callback(handler)"),
        _EDIT,
        (_RUN, _HANDLER),
        {"registry.py", "entry.py"},
    ),
    "keyword-argument": (
        _passer("return run_callback(fn=handler)"),
        _EDIT,
        (_RUN, _HANDLER),
        {"registry.py", "entry.py"},
    ),
    "method-reference": (
        _passer(
            "obj = Holder()\n    return run_callback(obj.meth)",
            "\n\nclass Holder:\n    def meth(self):\n        return 1\n",
        ),
        _EDIT,
        (_RUN, f"{PROJECT}.entry.Holder.meth"),
        {"registry.py", "entry.py"},
    ),
    "assignment-alias": (
        _passer("b = handler\n    return run_callback(b)"),
        _EDIT,
        (_RUN, _HANDLER),
        {"registry.py", "entry.py"},
    ),
    "module-level-call": (
        {
            **_passer("return 0"),
            "entry.py": (
                "from registry import run_callback\n\n\n"
                "def handler():\n"
                '    return "handled"\n\n\n'
                "run_callback(handler)\n"
            ),
        },
        _EDIT,
        (_RUN, _HANDLER),
        {"registry.py", "entry.py"},
    ),
    "closure-invocation": (
        {
            **_passer("return run_callback(handler)"),
            "registry.py": _INVOKER.replace(
                "    return fn()\n",
                "    def later():\n        return fn()\n\n    return later()\n",
            ),
        },
        _EDIT,
        (_RUN, _HANDLER),
        {"registry.py", "entry.py"},
    ),
    "class-method": (
        {
            **_passer("return Registry().run(handler)"),
            "registry.py": (
                "from util import log\n\n\n"
                "class Registry:\n"
                "    def run(self, fn):\n"
                '        log("running")\n'
                "        return fn()\n\n\n"
                "def describe():\n"
                '    return "registry"\n'
            ),
            "entry.py": (
                "from registry import Registry\n\n\n"
                "def handler():\n"
                '    return "handled"\n\n\n'
                "def main():\n    return Registry().run(handler)\n"
            ),
        },
        _EDIT,
        (f"{PROJECT}.registry.Registry.run", _HANDLER),
        {"registry.py", "entry.py"},
    ),
    "forwarding": (
        _forwarding("return run_callback(cb)"),
        _EDIT,
        (_RUN, _HANDLER),
        {"registry.py", "wrap.py", "entry.py"},
    ),
    "keyword-forwarding": (
        _forwarding("return run_callback(fn=cb)"),
        _EDIT,
        (_RUN, _HANDLER),
        {"registry.py", "wrap.py", "entry.py"},
    ),
    "aliased-forwarding": (
        _forwarding("return rc(cb)", "from registry import run_callback as rc"),
        _EDIT,
        (_RUN, _HANDLER),
        {"registry.py", "wrap.py", "entry.py"},
    ),
    "module-forwarding": (
        _forwarding("return registry.run_callback(cb)", "import registry"),
        _EDIT,
        (_RUN, _HANDLER),
        {"registry.py", "wrap.py", "entry.py"},
    ),
    "factory-return": (
        _factory("return factory()(handler)"),
        _EDIT,
        (_INVOKE, _HANDLER),
        {"registry.py", "facade.py", "entry.py"},
    ),
    "factory-alias": (
        _factory("f = factory()\n    return f(handler)"),
        _EDIT,
        (_INVOKE, _HANDLER),
        {"registry.py", "facade.py", "entry.py"},
    ),
    "factory-chain": (
        {
            **_factory("return outer()(handler)"),
            "outer.py": "import facade\n\n\ndef outer():\n    return facade.factory()\n",
            "entry.py": (
                "from outer import outer\n\n\n"
                "def handler():\n"
                '    return "handled"\n\n\n'
                "def main():\n    return outer()(handler)\n"
            ),
        },
        _EDIT,
        (_INVOKE, _HANDLER),
        {"registry.py", "facade.py", "outer.py", "entry.py"},
    ),
    "returned-invoker": (
        {
            **_passer("return 0"),
            "getter.py": (
                "from registry import run_callback\n\n\n"
                "def get():\n    return run_callback\n"
            ),
            "entry.py": (
                "from getter import get\n\n\n"
                "def handler():\n"
                '    return "handled"\n\n\n'
                "def main():\n    return get()(handler)\n"
            ),
        },
        _EDIT,
        (_RUN, _HANDLER),
        {"registry.py", "getter.py", "entry.py"},
    ),
    "decorator": (
        {
            **_passer("return 0"),
            "registry.py": _INVOKER
            + "\n\ndef deco(fn):\n    def wrapper():\n        return fn()\n\n"
            "    return wrapper\n",
            "entry.py": (
                "from registry import deco\n\n\n"
                "@deco\ndef handler():\n"
                '    return "handled"\n'
            ),
        },
        _EDIT,
        (f"{PROJECT}.entry", f"{PROJECT}.registry.deco"),
        {"registry.py"},
    ),
    "partial": (
        _passer(
            "return functools.partial(run_callback, handler)()",
            "import functools",
        ),
        _EDIT,
        (f"{PROJECT}.entry.main", _HANDLER),
        {"registry.py", "entry.py"},
    ),
    "js-invoker": (
        {
            "util.js": _JS_LOG,
            "registry.js": (
                "import { log } from './util';\n\n"
                "export function runCallback(fn) {\n  log('running');\n  return fn();\n}\n"
            ),
            "entry.js": (
                "import { runCallback } from './registry';\n\n"
                "function handler() {\n  return 1;\n}\n\n"
                "export function main() {\n  return runCallback(handler.bind(null));\n}\n"
            ),
        },
        _JS_EDIT,
        (f"{PROJECT}.registry.runCallback", f"{PROJECT}.entry.handler"),
        {"registry.js", "entry.js"},
    ),
    "js-arrow-argument": (
        {
            "util.js": _JS_LOG,
            "registry.js": (
                "import { log } from './util';\n\n"
                "export function runCallback(fn) {\n  log('running');\n  return fn();\n}\n"
            ),
            "entry.js": (
                "import { runCallback } from './registry';\n\n"
                "export function main() {\n  return runCallback(() => 1);\n}\n"
            ),
        },
        _JS_EDIT,
        (f"{PROJECT}.registry.runCallback", f"{PROJECT}.entry.main.anonymous_3_21"),
        {"registry.js", "entry.js"},
    ),
    "js-forwarding": (
        {
            "util.js": _JS_LOG,
            "registry.js": (
                "import { log } from './util';\n\n"
                "export function runCallback(fn) {\n  log('running');\n  return fn();\n}\n"
            ),
            "wrap.js": (
                "import { runCallback } from './registry';\n\n"
                "export function wrap(cb) {\n  return runCallback(cb);\n}\n"
            ),
            "entry.js": (
                "import { wrap } from './wrap';\n\n"
                "function handler() {\n  return 1;\n}\n\n"
                "export function main() {\n  return wrap(handler);\n}\n"
            ),
        },
        _JS_EDIT,
        (f"{PROJECT}.registry.runCallback", f"{PROJECT}.entry.handler"),
        {"registry.js", "wrap.js", "entry.js"},
    ),
    "js-factory-alias": (
        {
            "util.js": _JS_LOG,
            "registry.js": (
                "import { log } from './util';\n\n"
                "export function make() {\n  log('making');\n"
                "  function invoke(cb) {\n    return cb();\n  }\n  return invoke;\n}\n"
            ),
            "entry.js": (
                "import { make } from './registry';\n\n"
                "function handler() {\n  return 1;\n}\n\n"
                "export function main() {\n  const f = make();\n  return f(handler);\n}\n"
            ),
        },
        _JS_EDIT,
        (f"{PROJECT}.registry.make.invoke", f"{PROJECT}.entry.handler"),
        {"registry.js", "entry.js"},
    ),
}


def _flow_edges(root: Path) -> set[tuple[str, str]]:
    return {
        (edge[1], edge[4])
        for edge in _clean(root)[1]
        if edge[2] == cs.RelationshipType.CALLS.value
    }


def test_each_flow_derivation_resyncs_as_a_fresh_index_has_it(
    tmp_path: Path,
) -> None:
    # Verify all 3 modes on core derivation, and representative derivations on reingest.
    core_files, core_edits, core_edge, core_reparsed = DERIVATIONS[
        "parameter-invocation"
    ]
    for mode in ("new", "reused", "reingest"):
        root = tmp_path / f"core_{mode}" / PROJECT
        _materialise(root, core_files)
        assert core_edge in _flow_edges(root)
        got = _late_flow_sync(root, core_edits, mode)
        assert core_reparsed <= got, (mode, sorted(got))
        assert not {"reader.py", "reader.js"} & got, (mode, sorted(got))

    for key in (
        "keyword-argument",
        "method-reference",
        "assignment-alias",
        "closure-invocation",
        "class-method",
        "forwarding",
        "factory-chain",
    ):
        if key not in DERIVATIONS:
            continue
        files, edits, edge, reparsed = DERIVATIONS[key]
        root = tmp_path / key / PROJECT
        _materialise(root, files)
        assert edge in _flow_edges(root), key
        got = _late_flow_sync(root, edits, "reingest")
        assert reparsed <= got, (key, sorted(got))
        assert not {"reader.py", "reader.js"} & got, (key, sorted(got))


_RUN = "def run_callback(fn):\n    return fn()\n"
_CALLBACKS = "def h1():\n    return 1\n\n\ndef h2():\n    return 2\n"
_PASS_H1 = (
    "import cbs\nfrom registry import run_callback\n\n\n"
    "def main():\n    return run_callback(cbs.h1)\n"
)
_NO_PASS = "from registry import run_callback\n\n\ndef handler():\n    return 1\n"
_MAKE = "def make():\n    def invoke(cb):\n        return cb()\n\n    return invoke\n"
_ALIAS_CALLER = (
    "from util import log\nfrom registry import make\n\n\n"
    "def handler():\n    return 1\n\n\n"
    "def main():\n    log(1)\n    return make()(handler)\n"
)
_WRAP = "from registry import run_callback\n\n\ndef wrap(cb):\n    return run_callback(cb)\n"
_JS_RUN = "export function runCallback(fn) {\n  return fn();\n}\n"
_JS_NO_PASS = (
    "import { runCallback } from './registry';\n\n"
    "export function handler() {\n  return 1;\n}\n"
)

CALL_SITE_EDITS: dict[str, tuple[dict[str, str], dict[str, str | None]]] = {
    "gains-a-callback": (
        {"registry.py": _RUN, "entry.py": _NO_PASS},
        {"entry.py": _NO_PASS + "\n\ndef main():\n    return run_callback(handler)\n"},
    ),
    "changes-its-callback": (
        {"registry.py": _RUN, "cbs.py": _CALLBACKS, "entry.py": _PASS_H1},
        {"entry.py": _PASS_H1.replace("h1", "h2")},
    ),
    "drops-its-callback": (
        {"registry.py": _RUN, "cbs.py": _CALLBACKS, "entry.py": _PASS_H1},
        {"entry.py": _PASS_H1.replace("run_callback(cbs.h1)", "None")},
    ),
    "changes-the-callback-a-local-holds": (
        {
            "registry.py": _RUN,
            "cbs.py": _CALLBACKS,
            "entry.py": _PASS_H1.replace(
                "    return run_callback(cbs.h1)",
                "    b = cbs.h1\n    return run_callback(b)",
            ),
        },
        {
            "entry.py": _PASS_H1.replace(
                "    return run_callback(cbs.h1)",
                "    b = cbs.h2\n    return run_callback(b)",
            )
        },
    ),
    "is-deleted": (
        {"registry.py": _RUN, "cbs.py": _CALLBACKS, "entry.py": _PASS_H1},
        {"entry.py": None},
    ),
    "gains-a-forwarded-callback": (
        {"registry.py": _RUN, "wrap.py": _WRAP, "entry.py": _NO_PASS},
        {
            "entry.py": "from wrap import wrap\n"
            + _NO_PASS
            + "\n\ndef main():\n    return wrap(handler)\n"
        },
    ),
    "gains-a-factory-callback": (
        {"registry.py": _MAKE, "entry.py": _NO_PASS},
        {
            "entry.py": "from registry import make\n"
            + _NO_PASS
            + "\n\ndef main():\n    return make()(handler)\n"
        },
    ),
    "re-parses-its-closure-call": (
        {"util.py": _LOG, "registry.py": _MAKE, "entry.py": _ALIAS_CALLER},
        _EDIT,
    ),
    "js-gains-a-callback": (
        {"registry.js": _JS_RUN, "entry.js": _JS_NO_PASS},
        {
            "entry.js": _JS_NO_PASS
            + "\nexport function main() {\n  return runCallback(handler);\n}\n"
        },
    ),
    "gains-a-handed-class": (
        {"registry.py": _RUN, "jobs.py": "class Job:\n    pass\n"},
        {
            "entry.py": (
                "from jobs import Job\nfrom registry import run_callback\n\n\n"
                "def main():\n    return run_callback(Job)\n"
            )
        },
    ),
    "gains-a-depth-2-chained-factory-callback": (
        {
            "invoke.py": "def invoke(cb):\n    return cb()\n",
            "middle.py": "from invoke import invoke\n\n\ndef middle():\n    return invoke\n",
            "outer.py": "from middle import middle\n\n\ndef outer():\n    return middle\n",
            "cbs.py": _CALLBACKS,
        },
        {
            "entry.py": (
                "from cbs import h1\nfrom outer import outer\n\n\n"
                "def main():\n    return outer()()(h1)\n"
            )
        },
    ),
}


def _apply_files(
    root: Path, before: dict[str, str], after: dict[str, str]
) -> list[str]:
    """Write `after` over the tree holding `before`, dated past the hash
    cache as a later save would be; the files it touched."""
    cache_mtime = state_file(root, cs.HASH_CACHE_FILENAME).stat().st_mtime
    touched: list[str] = []
    for rel in sorted({*before, *after}):
        path = root / rel
        if rel not in after:
            path.unlink()
        elif before.get(rel) != after[rel]:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(after[rel], encoding="utf-8")
            os.utime(path, (cache_mtime + 1, cache_mtime + 1))
        else:
            continue
        touched.append(rel)
    os.utime(root, (cache_mtime + 1, cache_mtime + 1))
    return touched


def _resync(
    base: Path, before: dict[str, str], after: dict[str, str | None], mode: str
) -> None:
    root = base / PROJECT
    _materialise(root, before)
    store = _StatefulIngestor()
    indexer = _updater(store, root)
    indexer.run(force=True)
    edited = {**before, **after}
    touched = _apply_files(
        root, before, {rel: text for rel, text in edited.items() if text is not None}
    )
    match mode:
        case "reingest":
            _updater(store, root).reingest([root / rel for rel in touched])
        case "reused":
            indexer.run()
        case _:
            _updater(store, root).run()
    synced, clean = _snapshot(store), _clean(root)
    assert synced == clean, _diff(synced, clean)


def test_a_call_site_brings_in_the_receiver_its_flow_edge_starts_in(
    tmp_path: Path,
) -> None:
    before_c, after_c = CALL_SITE_EDITS["changes-its-callback"]
    for mode in ("new", "reused", "reingest"):
        _resync(tmp_path / f"chg_{mode}", before_c, after_c, mode)
    for key, (before, after) in CALL_SITE_EDITS.items():
        if key == "changes-its-callback":
            continue
        _resync(tmp_path / key, before, after, "reingest")


_SPEC = (
    "class Spec:\n    def __init__(self, handler):\n        self.handler = handler\n"
)
_SITE = (
    "from cbs import h1\nfrom spec import Spec\n\n\n"
    "def build():\n    return Spec(handler=h1)\n"
)
_FIRE = "from spec import Spec\n\n\ndef fire(spec: Spec):\n    return spec.handler()\n"
_FIELD = {"spec.py": _SPEC, "cbs.py": _CALLBACKS, "site.py": _SITE, "fire.py": _FIRE}
FIELD_SITE_EDITS: dict[str, dict[str, str | None]] = {
    "site-is-deleted": {"site.py": None, "fire.py": _FIRE + "# edited\n"},
    "site-binds-another-function": {
        "site.py": _SITE.replace("h1", "h2"),
        "fire.py": _FIRE + "# edited\n",
    },
}


def test_a_field_call_reaches_what_its_construction_sites_bind_now(
    tmp_path: Path,
) -> None:
    for key, after in FIELD_SITE_EDITS.items():
        _resync(tmp_path / key, _FIELD, after, "reused")


# Per-project flow state (#3835) records which files construct a class with a
# callable field, which files call a field, and each class's ctor metadata, so
# a field call and its construction sites resync cleanly even when edited apart.
_RESYNC_APART_FIELD_EDITS = [
    pytest.param(
        {"fire.py": _FIRE + "# edited\n"},
        mode,
        id=f"field-call-alone-{mode}",
    )
    for mode in ("new", "reused", "reingest")
] + [
    pytest.param(
        {"site.py": _SITE.replace("h1", "h2")},
        mode,
        id=f"site-alone-{mode}",
    )
    for mode in ("new", "reused", "reingest")
]


@pytest.mark.parametrize(("after", "mode"), _RESYNC_APART_FIELD_EDITS)
def test_a_field_call_and_its_sites_resync_apart(
    temp_repo: Path, after: dict[str, str | None], mode: str
) -> None:
    _resync(temp_repo, _FIELD, after, mode)


@pytest.mark.parametrize("mode", ["new", "reused", "reingest"])
def test_a_new_field_site_reaches_an_existing_field_call(
    temp_repo: Path, mode: str
) -> None:
    before = {key: text for key, text in _FIELD.items() if key != "site.py"}
    _resync(temp_repo, before, {"site.py": _SITE}, mode)


@pytest.mark.parametrize("mode", ["new", "reused", "reingest"])
def test_deleting_a_field_site_alone_drops_the_field_call_edge(
    temp_repo: Path, mode: str
) -> None:
    _resync(temp_repo, _FIELD, {"site.py": None}, mode)


@pytest.mark.parametrize("mode", ["new", "reused", "reingest"])
def test_editing_one_of_two_field_sites_keeps_the_other_sites_edge(
    temp_repo: Path, mode: str
) -> None:
    site2 = (
        "from cbs import h2\nfrom spec import Spec\n\n\n"
        "def build_two():\n    return Spec(handler=h2)\n"
    )
    before = {**_FIELD, "site2.py": site2}
    _resync(temp_repo, before, {"site.py": _SITE.replace("h1", "h2")}, mode)


def test_positional_renamed_ctor_field_survives_comment_edit_then_fire_edit(
    temp_repo: Path,
) -> None:
    # A comment-only edit to site.py on a fresh updater must keep the persisted
    # resolved (Spec, cb) site even though spec.py did not re-parse, so a
    # subsequent fire.py-only sync still brings site.py and spec.py in.
    before = {
        "spec.py": (
            "class Spec:\n    def __init__(self, handler):\n        self.cb = handler\n"
        ),
        "cbs.py": _CALLBACKS,
        "site.py": (
            "from cbs import h1\nfrom spec import Spec\n\n\n"
            "def build():\n    return Spec(h1)\n"
        ),
        "fire.py": (
            "from spec import Spec\n\n\ndef fire(spec: Spec):\n    return spec.cb()\n"
        ),
    }
    root = temp_repo / PROJECT
    _materialise(root, before)
    store = _StatefulIngestor()
    _updater(store, root).run(force=True)

    after_site_comment = {**before, "site.py": before["site.py"] + "# note\n"}
    _apply_files(root, before, after_site_comment)
    _updater(store, root).run()

    after_fire_comment = {
        **after_site_comment,
        "fire.py": before["fire.py"] + "# note\n",
    }
    _apply_files(root, after_site_comment, after_fire_comment)
    _updater(store, root).run()

    assert _snapshot(store) == _clean(root), _diff(_snapshot(store), _clean(root))


# Go forwards a func value as Python does: wrap.Wrap hands its parameter to
# registry.RunCallback, which calls it, and the call pass binds the
# callback entry.go passes through the pass-through.
_GO_WRAP = {
    "go.mod": "module example.com/m\n\ngo 1.21\n",
    "util/util.go": "package util\n\nfunc Log(msg string) {}\n",
    "registry/registry.go": (
        'package registry\n\nimport "example.com/m/util"\n\n'
        "func RunCallback(fn func() int) int {\n"
        '\tutil.Log("running")\n'
        "\treturn fn()\n}\n"
    ),
    "wrap/wrap.go": (
        'package wrap\n\nimport "example.com/m/registry"\n\n'
        "func Wrap(cb func() int) int {\n\treturn registry.RunCallback(cb)\n}\n"
    ),
    "entry/entry.go": (
        'package entry\n\nimport "example.com/m/wrap"\n\n'
        "func handler() int {\n\treturn 1\n}\n\n"
        "func Main() int {\n\treturn wrap.Wrap(handler)\n}\n"
    ),
}


@pytest.mark.usefixtures("treesitter_go")
def test_a_go_forwarder_brings_in_its_callers(temp_repo: Path) -> None:
    root = temp_repo / PROJECT
    _materialise(root, _GO_WRAP)
    assert any(target.endswith(".handler") for _source, target in _flow_edges(root))
    got = _late_flow_sync(
        root,
        {"util/util.go": "package util\n\nfunc Log(msg string, level int) {}\n"},
        "reingest",
    )
    assert {"wrap/wrap.go", "entry/entry.go"} <= got, sorted(got)


# Go's call-site fingerprint (#3835) moves when a call gains, changes or drops
# a callback, bringing the receiver in, while a comment-only edit keeps the
# fingerprint and leaves the receiver out of the re-parse.
_GO_RUN = {
    "go.mod": _GO_WRAP["go.mod"],
    "registry/registry.go": (
        "package registry\n\nfunc RunCallback(fn func() int) int {\n\treturn fn()\n}\n"
    ),
    "entry/entry.go": (
        'package entry\n\nimport "example.com/m/registry"\n\n'
        "func handler() int {\n\treturn 1\n}\n\n"
        "func other() int {\n\treturn 2\n}\n\n"
        "func Main() int {\n\treturn registry.RunCallback(nil)\n}\n"
    ),
}


@pytest.mark.usefixtures("treesitter_go")
@pytest.mark.parametrize("mode", ["new", "reused", "reingest"])
def test_a_go_call_site_edit_keeps_its_receivers_edges(
    temp_repo: Path, mode: str
) -> None:
    after = _GO_RUN["entry/entry.go"].replace(
        "RunCallback(nil)", "RunCallback(handler)"
    )
    _resync(temp_repo, _GO_RUN, {"entry/entry.go": after}, mode)


@pytest.mark.usefixtures("treesitter_go")
@pytest.mark.parametrize("mode", ["new", "reused", "reingest"])
@pytest.mark.parametrize(
    ("start_arg", "end_arg"),
    [("handler", "other"), ("handler", "nil")],
    ids=["switches-callback", "drops-callback"],
)
def test_a_go_call_site_switches_or_drops_its_callback(
    temp_repo: Path, start_arg: str, end_arg: str, mode: str
) -> None:
    before = {
        **_GO_RUN,
        "entry/entry.go": _GO_RUN["entry/entry.go"].replace(
            "RunCallback(nil)", f"RunCallback({start_arg})"
        ),
    }
    after = before["entry/entry.go"].replace(
        f"RunCallback({start_arg})", f"RunCallback({end_arg})"
    )
    _resync(temp_repo, before, {"entry/entry.go": after}, mode)


@pytest.mark.usefixtures("treesitter_go")
@pytest.mark.parametrize("mode", ["new", "reingest"])
def test_a_go_comment_edit_does_not_pull_in_callback_receiver(
    temp_repo: Path, mode: str
) -> None:
    # Callback lives in its own package (`cbs`) so `registry` holds no edge
    # into `entry`: only a call-site fingerprint change should pull `registry` in.
    before = {
        "go.mod": _GO_WRAP["go.mod"],
        "cbs/cbs.go": "package cbs\n\nfunc Handler() int {\n\treturn 1\n}\n",
        "registry/registry.go": _GO_RUN["registry/registry.go"],
        "entry/entry.go": (
            'package entry\n\nimport (\n\t"example.com/m/cbs"\n'
            '\t"example.com/m/registry"\n)\n\n'
            "func Main() int {\n\treturn registry.RunCallback(cbs.Handler)\n}\n"
        ),
    }
    root = temp_repo / PROJECT
    _materialise(root, before)
    got = _late_flow_sync(
        root,
        {"entry/entry.go": before["entry/entry.go"] + "// harmless comment\n"},
        mode,
    )
    assert "entry/entry.go" in got
    assert "registry/registry.go" not in got, sorted(got)


_CPP_RUN = {
    "registry.hpp": "void run_callback(void (*fn)());\n",
    "registry.cpp": (
        '#include "registry.hpp"\n\nvoid run_callback(void (*fn)()) {\n    fn();\n}\n'
    ),
    "entry.cpp": (
        '#include "registry.hpp"\n\n'
        "void handler() {}\n"
        "void other() {}\n"
        "void main_fn() {\n    run_callback(nullptr);\n}\n"
    ),
}


@pytest.mark.parametrize("mode", ["new", "reused", "reingest"])
@pytest.mark.parametrize(
    ("start_arg", "end_arg"),
    [
        ("nullptr", "handler"),
        ("nullptr", "&handler"),
        ("handler", "other"),
        ("handler", "nullptr"),
    ],
    ids=["gains-callback", "gains-address-of", "switches-callback", "drops-callback"],
)
def test_a_cpp_call_site_edit_keeps_its_receivers_edges(
    temp_repo: Path, start_arg: str, end_arg: str, mode: str
) -> None:
    before = {
        **_CPP_RUN,
        "entry.cpp": _CPP_RUN["entry.cpp"].replace(
            "run_callback(nullptr)", f"run_callback({start_arg})"
        ),
    }
    after = before["entry.cpp"].replace(
        f"run_callback({start_arg})", f"run_callback({end_arg})"
    )
    _resync(temp_repo, before, {"entry.cpp": after}, mode)


@pytest.mark.parametrize("mode", ["new", "reingest"])
def test_a_cpp_comment_edit_does_not_pull_in_callback_receiver(
    temp_repo: Path, mode: str
) -> None:
    # Callback lives in its own translation unit (`cbs`) so `registry.cpp`
    # holds no edge into `entry.cpp`.
    before = {
        "cbs.hpp": "void handler();\n",
        "cbs.cpp": '#include "cbs.hpp"\n\nvoid handler() {}\n',
        "registry.hpp": _CPP_RUN["registry.hpp"],
        "registry.cpp": _CPP_RUN["registry.cpp"],
        "entry.cpp": (
            '#include "cbs.hpp"\n#include "registry.hpp"\n\n'
            "void main_fn() {\n    run_callback(handler);\n}\n"
        ),
    }
    root = temp_repo / PROJECT
    _materialise(root, before)
    got = _late_flow_sync(
        root,
        {"entry.cpp": before["entry.cpp"] + "// harmless comment\n"},
        mode,
    )
    assert "entry.cpp" in got
    assert "registry.cpp" not in got, sorted(got)


@pytest.mark.usefixtures("treesitter_go")
@pytest.mark.parametrize("mode", ["new", "reused", "reingest"])
def test_a_new_go_call_site_brings_in_its_receiver(temp_repo: Path, mode: str) -> None:
    caller = _GO_RUN["entry/entry.go"].replace(
        "RunCallback(nil)", "RunCallback(handler)"
    )
    _resync(
        temp_repo,
        {key: text for key, text in _GO_RUN.items() if key != "entry/entry.go"},
        {"entry/entry.go": caller},
        mode,
    )


_SAME_NAME_KEYWORD_FILES = {
    "util.py": _LOG,
    "a.py": "from util import log\n\n\ndef run(cb):\n    log(1)\n    return cb()\n",
    "b.py": "from util import log\n\n\ndef run(fn):\n    log(1)\n    return fn()\n",
    "wrap.py": "from b import run\n\n\ndef wrap(cb):\n    return run(fn=cb)\n",
    "entry.py": (
        "from wrap import wrap\n\n\ndef handler():\n    return 1\n\n\n"
        "def main():\n    return wrap(handler)\n"
    ),
}


def test_same_named_invokers_preserve_all_keyword_parameter_names(
    temp_repo: Path,
) -> None:
    root = temp_repo / PROJECT
    _materialise(root, _SAME_NAME_KEYWORD_FILES)
    assert (f"{PROJECT}.b.run", f"{PROJECT}.entry.handler") in _flow_edges(root)
    got = _late_flow_sync(root, _EDIT, "reingest")
    assert {"a.py", "b.py", "wrap.py", "entry.py"} <= got, sorted(got)


def test_ctor_param_rename_invalidation_on_reused_updater(temp_repo: Path) -> None:
    # Changing `self.old = handler` to `self.handler = handler` on a reused
    # updater must drop the stale `handler -> old` rename so `spec.handler()`
    # binds `h1` just like a fresh index.
    before = {
        "spec.py": (
            "class Spec:\n    def __init__(self, handler):\n"
            "        self.old = handler\n"
        ),
        "cbs.py": _CALLBACKS,
        "site.py": _SITE,
        "fire.py": (
            "from spec import Spec\n\n\ndef fire(spec: Spec):\n    return spec.old()\n"
        ),
    }
    after: dict[str, str | None] = {
        "spec.py": _SPEC,
        "site.py": _SITE + "# edited\n",
        "fire.py": _FIRE,
    }
    _resync(temp_repo, before, after, "reused")


class _FlowCallerOutage(_StatefulIngestor):
    def __init__(self) -> None:
        super().__init__()
        self.down = False

    def fetch_all(
        self, query: str, params: PropertyDict | None = None
    ) -> list[ResultRow]:
        if self.down and query == cs.CYPHER_FLOW_REFERENCES:
            raise RuntimeError("flow caller lookup failed")
        return super().fetch_all(query, params)


@pytest.mark.parametrize("mode", ["new", "reingest"])
def test_incremental_sync_aborts_when_flow_caller_lookup_fails(
    temp_repo: Path, mode: str
) -> None:
    root = temp_repo / PROJECT
    files = {
        "util.py": _LOG,
        "registry.py": _INVOKER,
        "entry.py": (
            "from registry import run_callback\n\n\n"
            "def handler():\n    return 1\n\n\n"
            "def main():\n    return run_callback(handler)\n"
        ),
    }
    _materialise(root, files)
    store = _FlowCallerOutage()
    _updater(store, root).run(force=True)
    _apply_files(root, files, {**files, **_EDIT})
    synced = _updater(store, root)
    cache = state_file(root, cs.HASH_CACHE_FILENAME)
    hashes = cache.read_bytes()
    store.down = True
    if mode == "new":
        with pytest.raises(RuntimeError, match="flow caller lookup failed"):
            synced.run()
    else:
        with pytest.raises(ReingestAborted, match="flow caller lookup failed"):
            synced.reingest([root / "util.py"])
    assert cache.read_bytes() == hashes
    assert not synced.committed


def test_reingest_pins_flow_source_bytes_used_for_planning(temp_repo: Path) -> None:
    # A flow-source file can keep unrelated callers. Mutating it on
    # disk right before writes start must not make reingest parse/hash bytes
    # that the callable-flow plan never saw.
    root = temp_repo / PROJECT
    before = {"registry.py": _RUN, "cbs.py": _CALLBACKS, "entry.py": _PASS_H1}
    _materialise(root, before)
    store = _StatefulIngestor()
    _updater(store, root).run(force=True)

    planned = _PASS_H1 + "# comment\n"
    _apply_files(root, before, {**before, "entry.py": planned})

    def mutate_after_plan() -> None:
        (root / "entry.py").write_text(_PASS_H1.replace("h1", "h2"), encoding="utf-8")

    synced = _updater(store, root)
    synced.reingest([root / "entry.py"], before_write=mutate_after_plan)
    # The graph must reflect `planned` (still calling h1, not h2).
    calls = {
        (edge[1], edge[4])
        for edge in _snapshot(store)[1]
        if edge[2] == cs.RelationshipType.CALLS.value
    }
    assert (f"{PROJECT}.registry.run_callback", f"{PROJECT}.cbs.h1") in calls, calls
    assert (f"{PROJECT}.registry.run_callback", f"{PROJECT}.cbs.h2") not in calls, calls
    # And the committed hash matches `planned`, so a subsequent sync sees h2.
    _updater(store, root).run()
    assert _snapshot(store) == _clean(root), _diff(_snapshot(store), _clean(root))


@pytest.mark.parametrize("mode", ["new", "reingest"])
def test_unreadable_flow_receiver_aborts_before_deletion_and_recovers(
    temp_repo: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    # CodeRabbit, PR #3812: an unreadable candidate receiver must abort
    # planning before any deletion rather than being cached as an empty file
    # and letting the new caller commit without the callback edge.
    root = temp_repo / PROJECT
    before = {"registry.py": _RUN, "cbs.py": _CALLBACKS}
    _materialise(root, before)
    store = _StatefulIngestor()
    _updater(store, root).run(force=True)

    _apply_files(root, before, {**before, "entry.py": _PASS_H1})
    cache = state_file(root, cs.HASH_CACHE_FILENAME)
    hashes = cache.read_bytes()
    registry_path = (root / "registry.py").resolve()
    import codebase_rag.graph_updater as gu

    real_read_bytes = gu.read_checkout_bytes

    def fail_on_registry(
        read_root: Path, path: Path | str, *args: object, **kwargs: object
    ) -> bytes:
        candidate = Path(path)
        full = candidate if candidate.is_absolute() else read_root / candidate
        if full.resolve() == registry_path:
            raise PermissionError("receiver temporarily unreadable")
        return real_read_bytes(read_root, path, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(gu, "read_checkout_bytes", fail_on_registry)
    synced = _updater(store, root)
    if mode == "new":
        with pytest.raises(PermissionError, match="receiver temporarily unreadable"):
            synced.run()
    else:
        with pytest.raises(ReingestAborted, match="receiver temporarily unreadable"):
            synced.reingest([root / "entry.py"])
    assert cache.read_bytes() == hashes
    assert not synced.committed

    monkeypatch.undo()
    retry = _updater(store, root)
    if mode == "new":
        retry.run()
    else:
        retry.reingest([root / "entry.py"])
    assert _snapshot(store) == _clean(root), _diff(_snapshot(store), _clean(root))


def test_batch_flow_closure_uses_same_bytes_for_analysis_and_parse(
    temp_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # CodeRabbit, PR #3812: if a candidate receiver mutates on disk between
    # candidate analysis and queuing, analysis and parsing must still see the
    # same bytes rather than combining v1's flow scan with v2's parse.
    other_src = "def fire(cb):\n    return cb()\n"
    v2_registry = (
        "from pkg.other import fire\n\n\ndef run_callback(cb):\n    return fire(cb)\n"
    )
    entry_src = (
        "from cbs import h1\n"
        "from pkg.registry import run_callback\n\n\n"
        "def main():\n    return run_callback(h1)\n"
    )
    root = temp_repo / PROJECT
    before = {
        "pkg/__init__.py": "",
        "pkg/other.py": other_src,
        "pkg/registry.py": _RUN,
        "cbs.py": _CALLBACKS,
    }
    _materialise(root, before)
    store = _StatefulIngestor()
    _updater(store, root).run(force=True)

    _apply_files(root, before, {**before, "entry.py": entry_src})
    registry_path = root / "pkg" / "registry.py"
    real_queue = GraphUpdater._queue_affected_callers
    mutated = False

    def mutate_before_queue(
        self: GraphUpdater,
        caller_keys: list[str],
        present: set[str],
        eligible_by_key: dict[str, Path],
        scan: _FileScan,
        reindexed_keys: list[str],
        prefetched: Mapping[str, bytes] | None = None,
    ) -> list[str]:
        nonlocal mutated
        if not mutated and "pkg/registry.py" in caller_keys:
            mutated = True
            registry_path.write_text(v2_registry, encoding="utf-8")
        return real_queue(
            self,
            caller_keys,
            present,
            eligible_by_key,
            scan,
            reindexed_keys,
            prefetched=prefetched,
        )

    monkeypatch.setattr(GraphUpdater, "_queue_affected_callers", mutate_before_queue)
    _updater(store, root).run()
    monkeypatch.undo()

    calls = {
        (edge[1], edge[4])
        for edge in _snapshot(store)[1]
        if edge[2] == cs.RelationshipType.CALLS.value
    }
    assert mutated
    assert (
        f"{PROJECT}.pkg.registry.run_callback",
        f"{PROJECT}.cbs.h1",
    ) in calls, calls

    _updater(store, root).run()
    assert _snapshot(store) == _clean(root), _diff(_snapshot(store), _clean(root))


@pytest.mark.parametrize("mode", ["new", "reingest"])
def test_wrapper_added_in_same_sync_brings_in_existing_receiver(
    temp_repo: Path, mode: str
) -> None:
    # Greptile, PR #3812: adding both a forwarding wrapper (`wrap.py`) and its
    # caller (`entry.py`) in the same sync must still follow `wrap` to the
    # already-indexed receiver (`registry.py`) so `run_callback -> h1` is emitted.
    wrap_src = (
        "from registry import run_callback\n\n\n"
        "def wrap(cb):\n    return run_callback(cb)\n"
    )
    entry_src = (
        "from cbs import h1\n"
        "from wrap import wrap\n\n\n"
        "def main():\n    return wrap(h1)\n"
    )
    root = temp_repo / PROJECT
    before = {"registry.py": _RUN, "cbs.py": _CALLBACKS}
    _materialise(root, before)
    store = _StatefulIngestor()
    _updater(store, root).run(force=True)

    after = {**before, "wrap.py": wrap_src, "entry.py": entry_src}
    _apply_files(root, before, after)
    synced = _updater(store, root)
    if mode == "new":
        synced.run()
    else:
        synced.reingest([root / "wrap.py", root / "entry.py"])

    assert _snapshot(store) == _clean(root), _diff(_snapshot(store), _clean(root))


@pytest.mark.parametrize("mode", ["new", "reingest"])
def test_aborted_sync_leaves_flow_state_file_untouched(
    temp_repo: Path, mode: str
) -> None:
    root = temp_repo / PROJECT
    before = {**_FIELD, "util.py": _LOG, "registry.py": _INVOKER}
    _materialise(root, before)
    store = _FlowCallerOutage()
    _updater(store, root).run(force=True)

    flow_files = list(
        state_file(root, cs.HASH_CACHE_FILENAME).parent.glob(
            cs.FLOW_STATE_PROJECT_TEMPLATE.format(digest="*")
        )
    )
    assert len(flow_files) == 1
    before_bytes = flow_files[0].read_bytes()

    _apply_files(
        root,
        before,
        {**before, **_EDIT, "site.py": _SITE.replace("h1", "h2")},
    )
    synced = _updater(store, root)
    store.down = True
    if mode == "new":
        with pytest.raises(RuntimeError, match="flow caller lookup failed"):
            synced.run()
    else:
        with pytest.raises(ReingestAborted, match="flow caller lookup failed"):
            synced.reingest([root / "util.py", root / "site.py"])
    assert flow_files[0].read_bytes() == before_bytes
    assert not synced.committed


@pytest.mark.usefixtures("treesitter_go")
@pytest.mark.parametrize("mode", ["new", "reingest"])
def test_go_wrapper_retargeting_forwarded_callback_updates_both_receivers(
    temp_repo: Path, mode: str
) -> None:
    # Greptile, PR #3900: changing a Go wrapper from `a.RunCallback(cb)` to
    # `b.RunCallback(cb)` where `cb` is a parameter must move the call-site
    # fingerprint and queue both the old and new receivers.
    before = {
        "go.mod": "module example.com/m\n\ngo 1.22\n",
        "a/a.go": "package a\n\nfunc RunCallback(cb func()) { cb() }\n",
        "b/b.go": "package b\n\nfunc RunCallback(cb func()) { cb() }\n",
        "wrap/wrap.go": (
            'package wrap\n\nimport "example.com/m/a"\n\n'
            "func Forward(cb func()) { a.RunCallback(cb) }\n"
        ),
        "entry/entry.go": (
            'package entry\n\nimport "example.com/m/wrap"\n\n'
            "func Handler() {}\n\nfunc Main() { wrap.Forward(Handler) }\n"
        ),
    }
    after: dict[str, str | None] = {
        "wrap/wrap.go": (
            'package wrap\n\nimport "example.com/m/b"\n\n'
            "func Forward(cb func()) { b.RunCallback(cb) }\n"
        ),
    }
    _resync(temp_repo, before, after, mode)


@pytest.mark.parametrize("mode", ["new", "reingest"])
def test_python_ctor_attr_rename_connects_unchanged_untyped_field_caller(
    temp_repo: Path, mode: str
) -> None:
    # Greptile + CodeRabbit, PR #3900: renaming `self.old = handler` to
    # `self.new = handler` in `Spec.__init__` must pull in an unchanged,
    # untyped caller invoking `obj.new()` even though saved ctor metadata still
    # records `old`.
    before = {
        "spec.py": (
            "class Spec:\n    def __init__(self, handler):\n"
            "        self.old = handler\n"
        ),
        "cbs.py": _CALLBACKS,
        "site.py": (
            "from cbs import h1\nfrom spec import Spec\n\n\n"
            "def build():\n    return Spec(h1)\n"
        ),
        "fire.py": "def fire(obj):\n    return obj.new()\n",
    }
    after: dict[str, str | None] = {
        "spec.py": (
            "class Spec:\n    def __init__(self, handler):\n"
            "        self.new = handler\n"
        ),
    }
    _resync(temp_repo, before, after, mode)


@pytest.mark.usefixtures("treesitter_go")
@pytest.mark.parametrize("mode", ["new", "reingest"])
def test_go_callback_import_retarget_updates_receiver_edges(
    temp_repo: Path, mode: str
) -> None:
    # CodeRabbit, PR #3900: changing `import cb "example.com/m/first"` to
    # `import cb "example.com/m/second"` while `registry.RunCallback(cb.Handler)`
    # stays verbatim must invalidate the call-site fingerprint and update the
    # receiver's CALLS edge.
    before = {
        "go.mod": "module example.com/m\n\ngo 1.22\n",
        "reg/reg.go": "package reg\n\nfunc RunCallback(cb func()) { cb() }\n",
        "first/first.go": "package first\n\nfunc Handler() {}\n",
        "second/second.go": "package second\n\nfunc Handler() {}\n",
        "entry/entry.go": (
            "package entry\n\nimport (\n"
            '\tcb "example.com/m/first"\n'
            '\t"example.com/m/reg"\n'
            ")\n\nfunc Main() { reg.RunCallback(cb.Handler) }\n"
        ),
    }
    after: dict[str, str | None] = {
        "entry/entry.go": (
            "package entry\n\nimport (\n"
            '\tcb "example.com/m/second"\n'
            '\t"example.com/m/reg"\n'
            ")\n\nfunc Main() { reg.RunCallback(cb.Handler) }\n"
        ),
    }
    _resync(temp_repo, before, after, mode)


@pytest.mark.usefixtures("treesitter_go")
@pytest.mark.parametrize("mode", ["new", "reingest"])
def test_go_factory_binding_swap_updates_receiver_edges(
    temp_repo: Path, mode: str
) -> None:
    # CodeRabbit, PR #3900: swapping `f := a.Make(); g := b.Other()` to
    # `f := b.Other(); g := a.Make()` keeps the same factory-name set but
    # changes which receiver `f(Handler)` reaches.
    before = {
        "go.mod": "module example.com/m\n\ngo 1.22\n",
        "a/a.go": (
            "package a\n\nfunc RunA(cb func()) { cb() }\n\n"
            "func Make() func(func()) { return RunA }\n"
        ),
        "b/b.go": (
            "package b\n\nfunc RunB(cb func()) { cb() }\n\n"
            "func Other() func(func()) { return RunB }\n"
        ),
        "entry/entry.go": (
            "package entry\n\nimport (\n"
            '\t"example.com/m/a"\n'
            '\t"example.com/m/b"\n'
            ")\n\nfunc Handler() {}\n\nfunc OtherHandler() {}\n\n"
            "func Main() {\n\tf := a.Make()\n\tg := b.Other()\n"
            "\tf(Handler)\n\tg(OtherHandler)\n}\n"
        ),
    }
    after: dict[str, str | None] = {
        "entry/entry.go": (
            "package entry\n\nimport (\n"
            '\t"example.com/m/a"\n'
            '\t"example.com/m/b"\n'
            ")\n\nfunc Handler() {}\n\nfunc OtherHandler() {}\n\n"
            "func Main() {\n\tf := b.Other()\n\tg := a.Make()\n"
            "\tf(Handler)\n\tg(OtherHandler)\n}\n"
        ),
    }
    _resync(temp_repo, before, after, mode)


@pytest.mark.parametrize("mode", ["new", "reingest"])
def test_python_class_body_alias_factory_stays_in_closure(
    temp_repo: Path, mode: str
) -> None:
    # CodeRabbit, PR #3900: a Python factory returning a class-body alias
    # (`run = invoke; def make(self): return self.run`) must remain in the
    # incremental closure even though `run` has no Function/Method node.
    before = {
        "registry.py": "def invoke(cb):\n    return cb()\n",
        "factory.py": (
            "from registry import invoke\n\n\n"
            "class Runner:\n    run = invoke\n\n"
            "    def make(self):\n        return self.run\n"
        ),
        "cbs.py": _CALLBACKS,
    }
    after: dict[str, str | None] = {
        "entry.py": (
            "from cbs import h1\nfrom factory import Runner\n\n\n"
            "def main():\n    return Runner().make()(h1)\n"
        ),
    }
    _resync(temp_repo, before, after, mode)


@pytest.mark.parametrize("mode", ["new", "reingest"])
def test_flow_state_save_failure_surfaces_and_holds_hash_cache(
    temp_repo: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    # CodeRabbit, PR #3900: a failure writing the flow-state file must surface
    # and prevent committing the hash cache (and clearing `_pending_flow_state`
    # on `run`) on both `run` and `reingest`.
    import codebase_rag.graph_updater as gu

    root = temp_repo / PROJECT
    before = dict(_FIELD)
    _materialise(root, before)
    store = _StatefulIngestor()
    _updater(store, root).run(force=True)

    cache = state_file(root, cs.HASH_CACHE_FILENAME)
    before_hashes = json.loads(cache.read_bytes())
    _apply_files(root, before, {**before, "site.py": "def make():\n    return None\n"})

    def fail_save(_path: Path, _state: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(gu, "_save_flow_state", fail_save)
    synced = _updater(store, root)
    if mode == "new":
        with pytest.raises(OSError, match="disk full"):
            synced.run()
        assert synced._pending_flow_state is not None
    else:
        with pytest.raises(OSError, match="disk full"):
            synced.reingest([root / "site.py"])
    held = json.loads(cache.read_bytes())
    assert held.keys() == before_hashes.keys()
    assert held["site.py"] == before_hashes["site.py"]
    # PR #3985: the unchanged files re-parsed with the edited one are marked
    # before their rows go, so the next run reads them again.
    assert all(
        held[key] in (digest, cs.HASH_CACHE_UNREADABLE)
        for key, digest in before_hashes.items()
    )
    assert not synced.committed


def test_save_flow_state_uses_exclusive_temp_and_ignores_planted_pid_symlink(
    tmp_path: Path,
) -> None:
    # CodeRabbit, PR #3900: `_save_flow_state` must use `_open_exclusive_temp`
    # so a planted symlink at `<state>.<pid>.tmp` is never followed or written.
    import codebase_rag.graph_updater as gu
    from codebase_rag.parsers.callable_flow_scope import FlowState

    state_path = tmp_path / ".cgr-flow-state-test.json"
    victim = tmp_path / "victim.txt"
    victim.write_text("untouched", encoding="utf-8")
    planted = state_path.with_name(f"{state_path.name}.{os.getpid()}.tmp")
    try:
        planted.symlink_to(victim)
    except OSError:
        pytest.skip("symlinks unavailable on this platform")

    gu._save_flow_state(state_path, FlowState(call_site_fps={"a.go": "abc"}))

    assert victim.read_text(encoding="utf-8") == "untouched"
    assert state_path.is_file()
    loaded = gu._load_flow_state(state_path)
    assert loaded is not None
    assert loaded.call_site_fps == {"a.go": "abc"}


def test_cacheless_full_build_survives_unwritable_flow_state_without_hash_cache(
    temp_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # CodeRabbit, PR #3900: an unwritable state dir on a cacheless full build
    # must warn and complete (matching checkout_state's cacheless contract)
    # without publishing a hash cache.
    import codebase_rag.graph_updater as gu

    root = temp_repo / PROJECT
    _materialise(root, _FIELD)
    store = _StatefulIngestor()

    def fail_save(_path: Path, _state: object) -> None:
        raise OSError("read-only state dir")

    monkeypatch.setattr(gu, "_save_flow_state", fail_save)
    updater = _updater(store, root)
    updater.run()

    assert not state_file(root, cs.HASH_CACHE_FILENAME).exists()
    assert updater._pending_flow_state is not None
    assert _snapshot(store) == _clean(root), _diff(_snapshot(store), _clean(root))


@pytest.mark.parametrize("mode", ["new", "reingest"])
def test_missing_flow_state_with_hash_cache_recovers_on_sync_and_aborts_reingest(
    temp_repo: Path, mode: str
) -> None:
    # CodeRabbit, PR #3900: when the flow-state file is missing while the hash
    # cache is intact, a batch sync must rebuild field closure across Python
    # files (keeping `fire -> h1`), while scoped `reingest` must abort before
    # deleting or committing hashes.
    root = temp_repo / PROJECT
    before = {
        "spec.py": _SPEC,
        "cbs.py": _CALLBACKS,
        "site.py": _SITE,
        "fire.py": "def fire(obj):\n    return obj.handler()\n",
    }
    _materialise(root, before)
    store = _StatefulIngestor()
    _updater(store, root).run(force=True)

    for flow_file in state_file(root, cs.HASH_CACHE_FILENAME).parent.glob(
        cs.FLOW_STATE_PROJECT_TEMPLATE.format(digest="*")
    ):
        flow_file.unlink()

    after = {
        **before,
        "fire.py": "def fire(obj):\n    # edited\n    return obj.handler()\n",
    }
    _apply_files(root, before, after)
    cache = state_file(root, cs.HASH_CACHE_FILENAME)
    before_hashes = cache.read_bytes()
    synced = _updater(store, root)
    if mode == "new":
        synced.run()
        assert _snapshot(store) == _clean(root), _diff(_snapshot(store), _clean(root))
    else:
        with pytest.raises(ReingestAborted, match="callable-flow state unavailable"):
            synced.reingest([root / "fire.py"])
        assert cache.read_bytes() == before_hashes
        assert not synced.reingest_mutated


def test_v1_flow_state_preserves_callable_field_edges_on_first_reingest(
    temp_repo: Path,
) -> None:
    # CodeRabbit, PR #3900: a valid v1 sidecar retains its compatible
    # callable-field records on the first scoped re-ingest after upgrade, so an
    # edit to an untyped caller preserves `fire -> h1` and upgrades to v2.
    import json

    root = temp_repo / PROJECT
    before = {
        "spec.py": _SPEC,
        "cbs.py": _CALLBACKS,
        "site.py": _SITE,
        "fire.py": "def fire(obj):\n    return obj.handler()\n",
    }
    _materialise(root, before)
    store = _StatefulIngestor()
    _updater(store, root).run(force=True)

    flow_files = list(
        state_file(root, cs.HASH_CACHE_FILENAME).parent.glob(
            cs.FLOW_STATE_PROJECT_TEMPLATE.format(digest="*")
        )
    )
    assert len(flow_files) == 1
    data = json.loads(flow_files[0].read_text(encoding="utf-8"))
    data["version"] = 1
    data["call_site_fps"] = {"stale.go": "old-v1-digest"}
    flow_files[0].write_text(json.dumps(data), encoding="utf-8")

    after = {
        **before,
        "fire.py": "def fire(obj):\n    # comment\n    return obj.handler()\n",
    }
    _apply_files(root, before, after)
    _updater(store, root).reingest([root / "fire.py"])

    assert _snapshot(store) == _clean(root), _diff(_snapshot(store), _clean(root))
    upgraded = json.loads(flow_files[0].read_text(encoding="utf-8"))
    assert upgraded["version"] == 2
    assert "stale.go" not in upgraded["call_site_fps"]


@pytest.mark.usefixtures("treesitter_go")
def test_pass3_ast_eviction_and_concurrent_edit_keeps_planned_go_fingerprint(
    temp_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # CodeRabbit, PR #3900: if a Go file is edited concurrently after Pass 2
    # planning and evicted from the AST cache before Pass 3, the persisted
    # call-site fingerprint must still reflect the planned bytes so the next
    # sync detects the concurrent callback change.
    root = temp_repo / PROJECT
    before = {
        "go.mod": "module example.com/m\n\ngo 1.22\n",
        "reg/reg.go": "package reg\n\nfunc RunCallback(cb func()) { cb() }\n",
        "cbs/cbs.go": "package cbs\n\nfunc First() {}\n\nfunc Second() {}\n",
        "entry/entry.go": (
            "package entry\n\nimport (\n"
            '\t"example.com/m/cbs"\n'
            '\t"example.com/m/reg"\n'
            ")\n\nfunc Main() { reg.RunCallback(cbs.First) }\n"
        ),
    }
    _materialise(root, before)
    store = _StatefulIngestor()
    _updater(store, root).run(force=True)

    commented = before["entry/entry.go"] + "// comment\n"
    _apply_files(root, before, {**before, "entry/entry.go": commented})

    concurrent = before["entry/entry.go"].replace("cbs.First", "cbs.Second")
    entry_path = root / "entry" / "entry.go"
    real_process_calls = GraphUpdater._process_function_calls

    def evict_and_edit_before_pass3(
        self: GraphUpdater, only: set[Path] | None = None
    ) -> None:
        self.ast_cache.clear()
        entry_path.write_text(concurrent, encoding="utf-8")
        real_process_calls(self, only=only)

    monkeypatch.setattr(
        GraphUpdater, "_process_function_calls", evict_and_edit_before_pass3
    )
    _updater(store, root).run()
    monkeypatch.setattr(GraphUpdater, "_process_function_calls", real_process_calls)

    # Make the concurrent write visible to the next sync's mtime check.
    cache_mtime = state_file(root, cs.HASH_CACHE_FILENAME).stat().st_mtime
    os.utime(entry_path, (cache_mtime + 2, cache_mtime + 2))
    _updater(store, root).run()
    assert _snapshot(store) == _clean(root), _diff(_snapshot(store), _clean(root))


@pytest.mark.usefixtures("treesitter_go")
@pytest.mark.parametrize("mode", ["new", "reingest"])
def test_go_multi_function_factory_swap_updates_separate_receiver_files(
    temp_repo: Path, mode: str
) -> None:
    # CodeRabbit, PR #3900: swapping `f := fa.Make()` and `f := fb.Make()`
    # across two functions `Left` and `Right` in the same Go file keeps the
    # same `(f, factory)` set and callback triples unless factory identity is
    # tied to the scoped callback call, and must update both separate receiver
    # files' callback edges.
    before = {
        "go.mod": "module example.com/m\n\ngo 1.22\n",
        "ra/ra.go": "package ra\n\nfunc RunA(cb func()) { cb() }\n",
        "rb/rb.go": "package rb\n\nfunc RunB(cb func()) { cb() }\n",
        "fa/fa.go": (
            'package fa\n\nimport "example.com/m/ra"\n\n'
            "func Make() func(func()) { return ra.RunA }\n"
        ),
        "fb/fb.go": (
            'package fb\n\nimport "example.com/m/rb"\n\n'
            "func Make() func(func()) { return rb.RunB }\n"
        ),
        "entry/handlers.go": "package entry\n\nfunc First() {}\n\nfunc Second() {}\n",
        "entry/entry.go": (
            "package entry\n\nimport (\n"
            '\t"example.com/m/fa"\n'
            '\t"example.com/m/fb"\n'
            ")\n\nfunc Left() {\n\tf := fa.Make()\n\tf(First)\n}\n\n"
            "func Right() {\n\tf := fb.Make()\n\tf(Second)\n}\n"
        ),
    }
    after: dict[str, str | None] = {
        "entry/entry.go": (
            "package entry\n\nimport (\n"
            '\t"example.com/m/fa"\n'
            '\t"example.com/m/fb"\n'
            ")\n\nfunc Left() {\n\tf := fb.Make()\n\tf(First)\n}\n\n"
            "func Right() {\n\tf := fa.Make()\n\tf(Second)\n}\n"
        ),
    }
    _resync(temp_repo, before, after, mode)
    calls = {
        (edge[1], edge[4])
        for edge in _clean(temp_repo / PROJECT)[1]
        if edge[2] == cs.RelationshipType.CALLS.value
    }
    assert (f"{PROJECT}.ra.ra.RunA", f"{PROJECT}.entry.handlers.Second") in calls
    assert (f"{PROJECT}.rb.rb.RunB", f"{PROJECT}.entry.handlers.First") in calls


@pytest.mark.usefixtures("treesitter_go")
@pytest.mark.parametrize("mode", ["new", "reingest"])
def test_go_forwarder_swap_between_two_functions_updates_both_receivers(
    temp_repo: Path, mode: str
) -> None:
    # CodeRabbit, PR #3900: swapping `a.RunA(cb)` and `b.RunB(cb)` between two
    # forwarders `Left` and `Right` in one Go file keeps the same unordered
    # `(callee, pos, arg)` set unless enclosing caller names are included.
    before = {
        "go.mod": "module example.com/m\n\ngo 1.22\n",
        "a/a.go": "package a\n\nfunc RunA(cb func()) { cb() }\n",
        "b/b.go": "package b\n\nfunc RunB(cb func()) { cb() }\n",
        "wrap/wrap.go": (
            "package wrap\n\nimport (\n"
            '\t"example.com/m/a"\n'
            '\t"example.com/m/b"\n'
            ")\n\nfunc Left(cb func()) { a.RunA(cb) }\n\n"
            "func Right(cb func()) { b.RunB(cb) }\n"
        ),
        "entry/entry.go": (
            'package entry\n\nimport "example.com/m/wrap"\n\n'
            "func First() {}\n\nfunc Second() {}\n\n"
            "func Main() {\n\twrap.Left(First)\n\twrap.Right(Second)\n}\n"
        ),
    }
    after: dict[str, str | None] = {
        "wrap/wrap.go": (
            "package wrap\n\nimport (\n"
            '\t"example.com/m/a"\n'
            '\t"example.com/m/b"\n'
            ")\n\nfunc Left(cb func()) { b.RunB(cb) }\n\n"
            "func Right(cb func()) { a.RunA(cb) }\n"
        ),
    }
    _resync(temp_repo, before, after, mode)


@pytest.mark.usefixtures("treesitter_go")
@pytest.mark.parametrize("mode", ["new", "reingest"])
def test_missing_sidecar_go_only_edit_keeps_python_incomplete_until_rebuilt(
    temp_repo: Path, mode: str
) -> None:
    # Greptile + CodeRabbit, PR #3900: in a mixed Python/Go project whose flow
    # sidecar was removed, a Go-only sync must keep `python_complete=False` so
    # a later edit to an untyped Python field caller still recovers on batch
    # sync and aborts cleanly on scoped `reingest`.
    root = temp_repo / PROJECT
    before = {
        "go.mod": "module example.com/m\n\ngo 1.22\n",
        "main.go": "package main\n\nfunc Run() {}\n",
        "spec.py": _SPEC,
        "cbs.py": _CALLBACKS,
        "site.py": _SITE,
        "fire.py": "def fire(obj):\n    return obj.handler()\n",
    }
    _materialise(root, before)
    store = _StatefulIngestor()
    _updater(store, root).run(force=True)

    for flow_file in state_file(root, cs.HASH_CACHE_FILENAME).parent.glob(
        cs.FLOW_STATE_PROJECT_TEMPLATE.format(digest="*")
    ):
        flow_file.unlink()

    mid = {**before, "main.go": "package main\n\n// comment\nfunc Run() {}\n"}
    _apply_files(root, before, mid)
    if mode == "new":
        _updater(store, root).run()
    else:
        _updater(store, root).reingest([root / "main.go"])

    after = {
        **mid,
        "fire.py": "def fire(obj):\n    # comment\n    return obj.handler()\n",
    }
    _apply_files(root, mid, after)
    synced = _updater(store, root)
    if mode == "new":
        synced.run()
        assert _snapshot(store) == _clean(root), _diff(_snapshot(store), _clean(root))
    else:
        with pytest.raises(ReingestAborted, match="callable-flow state unavailable"):
            synced.reingest([root / "fire.py"])
        assert not synced.reingest_mutated


def test_corrupt_utf8_and_non_object_flow_sidecar_handled_as_unavailable(
    temp_repo: Path,
) -> None:
    # CodeRabbit, PR #3900: invalid UTF-8 bytes or a non-object `field_sites`
    # table in the sidecar must be treated as unavailable state (recovering on
    # batch sync and aborting scoped `reingest`).
    import json

    root = temp_repo / PROJECT
    before = {
        "spec.py": _SPEC,
        "cbs.py": _CALLBACKS,
        "site.py": _SITE,
        "fire.py": "def fire(obj):\n    return obj.handler()\n",
    }
    _materialise(root, before)
    store = _StatefulIngestor()
    _updater(store, root).run(force=True)

    flow_files = list(
        state_file(root, cs.HASH_CACHE_FILENAME).parent.glob(
            cs.FLOW_STATE_PROJECT_TEMPLATE.format(digest="*")
        )
    )
    assert len(flow_files) == 1
    flow_files[0].write_text(
        json.dumps(
            {
                "version": 2,
                "field_sites": [],
                "field_calls": {},
                "field_ctors": {},
                "call_site_fps": {},
            }
        ),
        encoding="utf-8",
    )
    after = {
        **before,
        "fire.py": "def fire(obj):\n    # c1\n    return obj.handler()\n",
    }
    _apply_files(root, before, after)
    aborted = _updater(store, root)
    with pytest.raises(ReingestAborted, match="callable-flow state unavailable"):
        aborted.reingest([root / "fire.py"])
    assert not aborted.reingest_mutated

    flow_files[0].write_bytes(b"\xff\xfe\x00not-utf8")
    _updater(store, root).run()
    assert _snapshot(store) == _clean(root), _diff(_snapshot(store), _clean(root))


def test_scoped_reingest_checks_same_stem_python_survivor_when_sidecar_missing(
    temp_repo: Path,
) -> None:
    # CodeRabbit, PR #3900: adding a same-stem `fire.pyi` pulls `fire.py` into
    # `survivors`; when the flow sidecar is missing, `_require_flow_state_for_reingest`
    # must check the final rewrite set and abort before deleting `fire.py`.
    root = temp_repo / PROJECT
    before = {
        "spec.py": _SPEC,
        "cbs.py": _CALLBACKS,
        "site.py": _SITE,
        "fire.py": "def fire(obj):\n    return obj.handler()\n",
    }
    _materialise(root, before)
    store = _StatefulIngestor()
    _updater(store, root).run(force=True)

    for flow_file in state_file(root, cs.HASH_CACHE_FILENAME).parent.glob(
        cs.FLOW_STATE_PROJECT_TEMPLATE.format(digest="*")
    ):
        flow_file.unlink()

    stub = root / "fire.pyi"
    stub.write_text("def fire(obj): ...\n", encoding="utf-8")
    synced = _updater(store, root)
    with pytest.raises(ReingestAborted, match="callable-flow state unavailable"):
        synced.reingest([stub])
    assert not synced.reingest_mutated


@pytest.mark.usefixtures("treesitter_go")
def test_single_file_run_does_not_mark_incomplete_python_flow_complete(
    temp_repo: Path,
) -> None:
    # CodeRabbit, PR #3900: when `python_complete` is False, a single-file
    # `run()` on `util.py` must refuse before deletion instead of claiming a
    # complete Python rebuild; a subsequent whole-project sync of `fire.py`
    # then still recovers the callable-field edge.
    import json

    root = temp_repo / PROJECT
    before = {
        "go.mod": "module example.com/m\n\ngo 1.22\n",
        "main.go": "package main\n\nfunc Run() {}\n",
        "spec.py": _SPEC,
        "cbs.py": _CALLBACKS,
        "site.py": _SITE,
        "fire.py": "def fire(obj):\n    return obj.handler()\n",
        "util.py": "def helper():\n    return 1\n",
    }
    _materialise(root, before)
    store = _StatefulIngestor()
    _updater(store, root).run(force=True)

    flow_files = list(
        state_file(root, cs.HASH_CACHE_FILENAME).parent.glob(
            cs.FLOW_STATE_PROJECT_TEMPLATE.format(digest="*")
        )
    )
    assert len(flow_files) == 1
    flow_files[0].unlink()

    mid = {**before, "main.go": "package main\n\n// comment\nfunc Run() {}\n"}
    _apply_files(root, before, mid)
    _updater(store, root).run()
    saved = json.loads(flow_files[0].read_text(encoding="utf-8"))
    assert saved["python_complete"] is False

    util_edited = {**mid, "util.py": "def helper():\n    return 2\n"}
    _apply_files(root, mid, util_edited)
    single = _updater(store, root / "util.py")
    with pytest.raises(RuntimeError, match="callable-flow state unavailable"):
        single.run()
    saved_after = json.loads(flow_files[0].read_text(encoding="utf-8"))
    assert saved_after["python_complete"] is False

    after = {
        **util_edited,
        "fire.py": "def fire(obj):\n    # comment\n    return obj.handler()\n",
    }
    _apply_files(root, util_edited, after)
    _updater(store, root).run()
    assert _snapshot(store) == _clean(root), _diff(_snapshot(store), _clean(root))
    saved_recovered = json.loads(flow_files[0].read_text(encoding="utf-8"))
    assert saved_recovered["python_complete"] is True


@pytest.mark.usefixtures("treesitter_go")
@pytest.mark.parametrize("mode", ["new", "reingest"])
def test_go_same_named_methods_swap_updates_receiver_edges(
    temp_repo: Path, mode: str
) -> None:
    # CodeRabbit, PR #3900: `Left.Forward` and `Right.Forward` in one Go file
    # share simple name `Forward`; including the receiver type in caller
    # identity distinguishes them without line numbers so swapping callees
    # updates both receivers while comment-only edits keep the fingerprint.
    from codebase_rag.parser_loader import load_parsers
    from codebase_rag.parsers.callable_flow_scope import (
        call_site_fingerprint,
        extract_file_calls,
    )

    before_wrap = (
        "package wrap\n\nimport (\n"
        '\t"example.com/m/a"\n'
        '\t"example.com/m/b"\n'
        ")\n\ntype Left struct{}\n\ntype Right struct{}\n\n"
        "func (Left) Forward(cb func()) { a.RunA(cb) }\n\n"
        "func (Right) Forward(cb func()) { b.RunB(cb) }\n"
    )
    comment_wrap = "// leading comment\n" + before_wrap
    swapped_wrap = (
        "package wrap\n\nimport (\n"
        '\t"example.com/m/a"\n'
        '\t"example.com/m/b"\n'
        ")\n\ntype Left struct{}\n\ntype Right struct{}\n\n"
        "func (Left) Forward(cb func()) { b.RunB(cb) }\n\n"
        "func (Right) Forward(cb func()) { a.RunA(cb) }\n"
    )
    parsers, _ = load_parsers()
    go_parser = parsers[cs.SupportedLanguage.GO]
    fp_before = call_site_fingerprint(
        extract_file_calls(
            go_parser.parse(before_wrap.encode()).root_node, cs.SupportedLanguage.GO
        ),
        set(),
    )
    fp_comment = call_site_fingerprint(
        extract_file_calls(
            go_parser.parse(comment_wrap.encode()).root_node, cs.SupportedLanguage.GO
        ),
        set(),
    )
    fp_swapped = call_site_fingerprint(
        extract_file_calls(
            go_parser.parse(swapped_wrap.encode()).root_node, cs.SupportedLanguage.GO
        ),
        set(),
    )
    assert fp_before == fp_comment
    assert fp_before != fp_swapped

    before = {
        "go.mod": "module example.com/m\n\ngo 1.22\n",
        "a/a.go": "package a\n\nfunc RunA(cb func()) { cb() }\n",
        "b/b.go": "package b\n\nfunc RunB(cb func()) { cb() }\n",
        "wrap/wrap.go": before_wrap,
        "entry/entry.go": (
            'package entry\n\nimport "example.com/m/wrap"\n\n'
            "func First() {}\n\nfunc Second() {}\n\n"
            "func Main() {\n\twrap.Left{}.Forward(First)\n"
            "\twrap.Right{}.Forward(Second)\n}\n"
        ),
    }
    _resync(temp_repo, before, {"wrap/wrap.go": swapped_wrap}, mode)


def test_cpp_same_named_methods_and_lambda_comments_fingerprint() -> None:
    # CodeRabbit, PR #3900: C++ same-named methods (inline and out-of-line)
    # include enclosing class/namespace in caller identity, and lambdas do not
    # leak line numbers into the digest.
    from codebase_rag.parser_loader import load_parsers
    from codebase_rag.parsers.callable_flow_scope import (
        call_site_fingerprint,
        extract_file_calls,
    )

    parsers, _ = load_parsers()
    cpp_parser = parsers[cs.SupportedLanguage.CPP]
    src_before = (
        "struct Left { void Forward(void (*cb)()) { run_a(cb); } };\n"
        "struct Right { void Forward(void (*cb)()) { run_b(cb); } };\n"
        "void call_lambda() { auto fn = []() { run_a(h1); }; fn(); }\n"
    )
    src_comment = "// top comment\n\n" + src_before
    src_swapped = (
        "struct Left { void Forward(void (*cb)()) { run_b(cb); } };\n"
        "struct Right { void Forward(void (*cb)()) { run_a(cb); } };\n"
        "void call_lambda() { auto fn = []() { run_a(h1); }; fn(); }\n"
    )
    callables = {"h1"}
    fp_before = call_site_fingerprint(
        extract_file_calls(
            cpp_parser.parse(src_before.encode()).root_node, cs.SupportedLanguage.CPP
        ),
        callables,
    )
    fp_comment = call_site_fingerprint(
        extract_file_calls(
            cpp_parser.parse(src_comment.encode()).root_node, cs.SupportedLanguage.CPP
        ),
        callables,
    )
    fp_swapped = call_site_fingerprint(
        extract_file_calls(
            cpp_parser.parse(src_swapped.encode()).root_node, cs.SupportedLanguage.CPP
        ),
        callables,
    )
    assert fp_before == fp_comment
    assert fp_before != fp_swapped


def test_missing_sidecar_held_construction_site_triggers_python_recovery(
    temp_repo: Path,
) -> None:
    # CodeRabbit, PR #3900: when the flow sidecar is missing, an edited
    # Python construction site whose interface fingerprint holds (e.g. a local
    # loop/alias binding passed to `Spec(handler=cb)`) must still trigger
    # Python recovery so an unchanged `fire(obj): obj.handler()` updates.
    root = temp_repo / PROJECT
    before = {
        "spec.py": _SPEC,
        "cbs.py": _CALLBACKS,
        "site.py": (
            "from cbs import h1, h2\nfrom spec import Spec\n\n\n"
            "def make():\n    for cb in (h1,):\n        return Spec(handler=cb)\n"
        ),
        "fire.py": "def fire(obj):\n    return obj.handler()\n",
    }
    _materialise(root, before)
    store = _StatefulIngestor()
    _updater(store, root).run(force=True)

    for flow_file in state_file(root, cs.HASH_CACHE_FILENAME).parent.glob(
        cs.FLOW_STATE_PROJECT_TEMPLATE.format(digest="*")
    ):
        flow_file.unlink()

    after = {
        **before,
        "site.py": (
            "from cbs import h1, h2\nfrom spec import Spec\n\n\n"
            "def make():\n    for cb in (h2,):\n        return Spec(handler=cb)\n"
        ),
    }
    _apply_files(root, before, after)
    _updater(store, root).run()
    assert _snapshot(store) == _clean(root), _diff(_snapshot(store), _clean(root))


@pytest.mark.parametrize("mode", ["new", "reused", "reingest"])
def test_stable_callback_provider_spares_unrelated_callers(
    tmp_path: Path, mode: str
) -> None:
    for case in (
        "parameter-invocation",
        "forwarding",
        "returned-invoker",
        "js-invoker",
    ):
        files, _, edge, _ = DERIVATIONS[case]
        root = tmp_path / case / PROJECT
        target = "registry.js" if case.startswith("js") else "registry.py"
        reader = "reader.js" if target.endswith(".js") else "reader.py"
        comment = "// comment" if reader.endswith(".js") else "# comment"
        if reader.endswith(".js"):
            files = {
                **files,
                target: files[target] + "\nexport function describe() { return 1; }\n",
                reader: "import {describe} from './registry';\nexport function show() {return describe();}\n",
            }
        _materialise(root, files)
        assert edge in _flow_edges(root)
        reparsed = _late_flow_sync(root, {target: files[target] + comment + "\n"}, mode)
        assert reader not in reparsed, (case, reparsed)
        assert ("entry.js" if target.endswith(".js") else "entry.py") in reparsed
