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
# | a call site gaining, changing or losing a callback, directly, through a forwarder or a factory, or by its file's deletion | the edge starts at the receiver | the receivers a new or deleted file, or an edited one whose interface fingerprint moved, hands a function to now (found by name, by the slot it is handed at) or did (by its old edges); an edited Go file, which has no fingerprint, is read against what the graph kept of it (`go_call_sites`): the receiver of each function a function whose code moved hands on, and the receivers holding a flow edge into a function of another file one of those named and no longer hands on (`test_a_go_call_site_handing_on_another_function_resyncs_its_receiver`, `test_a_go_function_handing_on_another_callback_resyncs_its_receiver`); an edited C++ file has no rule, as nothing says its calls moved |
# | a local handed on (`b = h; run(b)`) bound anew | the same | the receivers an edited file hands a local it assigns, even when its fingerprint held: the fingerprint keeps the argument's text only |
# | decorator, `functools.partial`, higher-order builtin | none: the edge starts at the call site, from its own walk | dependents |
# | attribute store (`Spec(handler=h)`, then `spec.handler()`) | the construction sites' bindings | the bindings are kept per site, so a re-walked or deleted site binds what it binds now; a field call re-parsed without its sites, and a site binding anew without the field call, have no rule (`test_a_field_call_and_its_sites_resync_apart`) |
from __future__ import annotations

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


@pytest.mark.parametrize(
    ("after", "mode"),
    [
        pytest.param(
            {"fire.py": _FIRE + "# edited\n"},
            "new",
            id="field-call-alone-new",
            marks=pytest.mark.xfail(strict=True, reason="no field-site rule"),
        ),
        pytest.param(
            {"site.py": _SITE.replace("h1", "h2")},
            "reingest",
            id="site-alone-reingest",
            marks=pytest.mark.xfail(strict=True, reason="no field-call rule"),
        ),
    ],
)
def test_a_field_call_and_its_sites_resync_apart(
    temp_repo: Path, after: dict[str, str | None], mode: str
) -> None:
    _resync(temp_repo, _FIELD, after, mode)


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


# Go has no interface fingerprint, and taking every Go edit as a change
# re-parsed half of golang/tools for one comment. So an edited Go call site
# is read against what the graph kept of its file: Main's code moved, and
# `handler`, which its old edges never named, brings in the receiver it is
# handed to. A new or deleted Go file is followed as any other.
_GO_RUN = {
    "go.mod": _GO_WRAP["go.mod"],
    "registry/registry.go": (
        "package registry\n\nfunc RunCallback(fn func() int) int {\n\treturn fn()\n}\n"
    ),
    "entry/entry.go": (
        'package entry\n\nimport "example.com/m/registry"\n\n'
        "func handler() int {\n\treturn 1\n}\n\n"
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
    _resync(temp_repo, _GO_RUN, {"entry/entry.go": after}, "new")


@pytest.mark.usefixtures("treesitter_go")
def test_a_new_go_call_site_brings_in_its_receiver(temp_repo: Path) -> None:
    caller = _GO_RUN["entry/entry.go"].replace(
        "RunCallback(nil)", "RunCallback(handler)"
    )
    _resync(
        temp_repo,
        {key: text for key, text in _GO_RUN.items() if key != "entry/entry.go"},
        {"entry/entry.go": caller},
        "reingest",
    )


# A Go call site handing its receiver a function of the receiver's own file:
# p.go, which defines Apply, invoking its parameter, and both callbacks, is
# not edited. Apply's edge to the callback starts in p.go and is written
# from q.go's walk, so p.go walks again when q.go's edit moves the callback:
# Main's code moved, so `p.B` handed on brings in the receiver it is handed
# to, and `p.A` no longer named the receivers holding a flow edge into it.
# An edit that moves no code handing a function on re-parses q.go alone: a
# comment, or a new function handing nothing.
_GO_APPLY = {
    "go.mod": _GO_WRAP["go.mod"],
    "p/p.go": (
        "package p\n\nfunc Apply(fn func() int) int {\n\treturn fn()\n}\n\n"
        "func A() int { return 1 }\n\nfunc B() int { return 2 }\n"
    ),
    "q/q.go": (
        'package q\n\nimport "example.com/m/p"\n\n'
        "func Main() int {\n\treturn p.Apply(p.A)\n}\n"
    ),
}
_GO_APPLY_SITE = _GO_APPLY["q/q.go"]
GO_CALLBACK_EDITS = {
    "another_function": _GO_APPLY_SITE.replace("Apply(p.A)", "Apply(p.B)"),
    "no_function": _GO_APPLY_SITE.replace("Apply(p.A)", "Apply(nil)"),
    "a_second_call": _GO_APPLY_SITE.replace("Apply(p.A)", "Apply(p.A) + p.Apply(p.B)"),
    # CodeRabbit on PR #3986: Main still writes `p.A`, but hands it on to
    # nothing, so the old callback is gone all the same.
    "no_function_but_still_named": _GO_APPLY_SITE.replace(
        "return p.Apply(p.A)", "_ = p.A\n\treturn p.Apply(nil)"
    ),
    "named_with_no_call": _GO_APPLY_SITE.replace(
        "return p.Apply(p.A)", "_ = p.A\n\treturn 0"
    ),
}
GO_SAME_CALLBACK_EDITS = {
    "a_comment": _GO_APPLY_SITE + "\n// edited\n",
    "a_comment_naming_another_function": _GO_APPLY_SITE.replace(
        "func Main", "// Main could hand p.B on.\nfunc Main"
    ),
    "a_function_handing_nothing": _GO_APPLY_SITE
    + "\nfunc Other() int {\n\treturn p.A()\n}\n",
}


@pytest.mark.usefixtures("treesitter_go")
@pytest.mark.parametrize("mode", ["new", "reused", "reingest"])
@pytest.mark.parametrize(
    "site", GO_CALLBACK_EDITS.values(), ids=GO_CALLBACK_EDITS.keys()
)
def test_a_go_call_site_handing_on_another_function_resyncs_its_receiver(
    temp_repo: Path, site: str, mode: str
) -> None:
    root = temp_repo / PROJECT
    _materialise(root, _GO_APPLY)
    assert ("proj.p.p.Apply", "proj.p.p.A") in _flow_edges(root)

    got = _late_flow_sync(root, {"q/q.go": site}, mode)

    assert got == {"p/p.go", "q/q.go"}, sorted(got)


@pytest.mark.usefixtures("treesitter_go")
@pytest.mark.parametrize("mode", ["new", "reused", "reingest"])
@pytest.mark.parametrize(
    "site", GO_SAME_CALLBACK_EDITS.values(), ids=GO_SAME_CALLBACK_EDITS.keys()
)
def test_a_go_call_site_handing_on_the_same_function_reparses_alone(
    temp_repo: Path, site: str, mode: str
) -> None:
    root = temp_repo / PROJECT
    _materialise(root, _GO_APPLY)

    got = _late_flow_sync(root, {"q/q.go": site}, mode)

    assert got == {"q/q.go"}, sorted(got)


# Each function of an edited Go file whose code moved brings in the
# receivers of the functions it hands on, by the package and name the call
# pass binds, and of those it named and no longer hands on (CodeRabbit on PR
# #3986): `b.Callback` is not `a.Callback`; Use's `p.B` counts however often
# Keep names it; and the parameter `B` of a literal beside Scoped's call
# does not hide the package's `B` from it. A function handed on through
# another import alias is handed on all the same, so its receiver walks
# again too, as it does for a function naming one it hands on to nothing;
# an edit leaving every handoff as it was re-parses q's package alone.
_GO_SCOPE = (
    'package q\n\nimport (\n\t"example.com/m/a"\n\t"example.com/m/b"\n'
    '\t"example.com/m/p"\n)\n\n'
    "func Other() int {\n\treturn p.Apply(a.Callback)\n}\n\n"
    "func Use() int {\n\treturn p.Apply(p.A)\n}\n\n"
    "func Keep() {\n\t_ = p.A\n\t_ = p.B\n\t_ = b.Callback\n}\n\n"
    "func Scoped() int {\n\t_ = A\n\t_ = func(B int) int { return 0 }\n"
    "\treturn p.Apply(A)\n}\n\n"
    "func Count() int {\n\treturn 0\n}\n"
)
_GO_FUNCTIONS = {
    **_GO_APPLY,
    "a/a.go": "package a\n\nfunc Callback() int { return 1 }\n",
    "b/b.go": "package b\n\nfunc Callback() int { return 2 }\n",
    "q/cb.go": "package q\n\nfunc A() int { return 1 }\n\nfunc B() int { return 2 }\n",
    "q/q.go": _GO_SCOPE,
}
# An edited Go file re-parses with the other files of its package.
_GO_PACKAGE_Q = {"q/q.go", "q/cb.go"}
GO_FUNCTION_CALLBACK_EDITS = {
    # Keep names p.A, which Use hands Apply, but hands it on to nothing:
    # the graph cannot tell such a name from a callback, so Apply walks
    # again, which loses it no edge.
    "a_function_naming_callbacks_it_hands_to_nothing": _GO_SCOPE.replace(
        "\t_ = b.Callback\n}", "\t_ = b.Callback\n\t_ = 1\n}"
    ),
    "a_namesake_of_another_package": _GO_SCOPE.replace(
        "p.Apply(a.Callback)", "p.Apply(b.Callback)"
    ),
    "one_another_function_names": _GO_SCOPE.replace(
        "return p.Apply(p.A)", "return p.Apply(p.B)"
    ),
    "one_a_literal_beside_binds": _GO_SCOPE.replace(
        "return p.Apply(A)", "return p.Apply(B)"
    ),
    "the_same_through_another_import_alias": _GO_SCOPE.replace(
        '\t"example.com/m/a"', '\tca "example.com/m/a"'
    ).replace("a.Callback", "ca.Callback"),
}
GO_FUNCTION_SAME_CALLBACK_EDITS = {
    "a_comment": _GO_SCOPE + "\n// edited\n",
    # In a function naming no function of the project.
    "a_statement_handing_nothing": _GO_SCOPE.replace(
        "func Count() int {\n", "func Count() int {\n\t_ = 1\n"
    ),
}


@pytest.mark.usefixtures("treesitter_go")
@pytest.mark.parametrize("mode", ["new", "reused", "reingest"])
@pytest.mark.parametrize(
    "site",
    GO_FUNCTION_CALLBACK_EDITS.values(),
    ids=GO_FUNCTION_CALLBACK_EDITS.keys(),
)
def test_a_go_function_handing_on_another_callback_resyncs_its_receiver(
    temp_repo: Path, site: str, mode: str
) -> None:
    root = temp_repo / PROJECT
    _materialise(root, _GO_FUNCTIONS)
    edges = _flow_edges(root)
    assert ("proj.p.p.Apply", "proj.a.a.Callback") in edges
    assert ("proj.p.p.Apply", "proj.q.cb.A") in edges

    got = _late_flow_sync(root, {"q/q.go": site}, mode)

    assert got == {"p/p.go", *_GO_PACKAGE_Q}, sorted(got)


@pytest.mark.usefixtures("treesitter_go")
@pytest.mark.parametrize("mode", ["new", "reused", "reingest"])
@pytest.mark.parametrize(
    "site",
    GO_FUNCTION_SAME_CALLBACK_EDITS.values(),
    ids=GO_FUNCTION_SAME_CALLBACK_EDITS.keys(),
)
def test_a_go_function_handing_on_the_same_callback_reparses_alone(
    temp_repo: Path, site: str, mode: str
) -> None:
    root = temp_repo / PROJECT
    _materialise(root, _GO_FUNCTIONS)

    got = _late_flow_sync(root, {"q/q.go": site}, mode)

    assert got == _GO_PACKAGE_Q, sorted(got)


# CodeRabbit on PR #3986: q imports h with a dot, so its bare `B` is h's, and
# handing it on brings in the receiver as `p.B` would. Handing it on as
# before, as a comment leaves it, re-parses q alone.
_GO_DOT = {
    "go.mod": _GO_WRAP["go.mod"],
    "p/p.go": _GO_APPLY["p/p.go"],
    "h/h.go": "package h\n\nfunc B() int { return 3 }\n",
    "q/q.go": (
        'package q\n\nimport (\n\t. "example.com/m/h"\n\t"example.com/m/p"\n)\n\n'
        "func Main() int {\n\treturn p.Apply(nil)\n}\n"
    ),
}
_GO_DOT_HANDED = _GO_DOT["q/q.go"].replace("p.Apply(nil)", "p.Apply(B)")


@pytest.mark.usefixtures("treesitter_go")
@pytest.mark.parametrize("mode", ["new", "reused", "reingest"])
def test_a_go_dot_imported_callback_handed_on_resyncs_its_receiver(
    temp_repo: Path, mode: str
) -> None:
    root = temp_repo / PROJECT
    _materialise(root, _GO_DOT)

    got = _late_flow_sync(root, {"q/q.go": _GO_DOT_HANDED}, mode)

    assert got == {"p/p.go", "q/q.go"}, sorted(got)
    assert ("proj.p.p.Apply", "proj.h.h.B") in _flow_edges(root)


@pytest.mark.usefixtures("treesitter_go")
@pytest.mark.parametrize("mode", ["new", "reused", "reingest"])
def test_a_go_dot_imported_callback_handed_on_as_before_reparses_alone(
    temp_repo: Path, mode: str
) -> None:
    root = temp_repo / PROJECT
    _materialise(root, {**_GO_DOT, "q/q.go": _GO_DOT_HANDED})
    assert ("proj.p.p.Apply", "proj.h.h.B") in _flow_edges(root)

    got = _late_flow_sync(root, {"q/q.go": _GO_DOT_HANDED + "\n// edited\n"}, mode)

    assert got == {"q/q.go"}, sorted(got)


# CodeRabbit on PR #3986: only q's import moves, from a to b, so Use's code
# and its hash hold, but `h.Callback` is b's now. Use counts as changed, so
# Apply walks again: the edge into a's Callback goes and b's comes.
_GO_REBOUND = {
    "go.mod": _GO_WRAP["go.mod"],
    "p/p.go": _GO_APPLY["p/p.go"],
    "a/a.go": "package a\n\nfunc Callback() int { return 1 }\n",
    "b/b.go": "package b\n\nfunc Callback() int { return 2 }\n",
    "q/q.go": (
        'package q\n\nimport (\n\th "example.com/m/a"\n\t"example.com/m/p"\n)\n\n'
        "func Use() int {\n\treturn p.Apply(h.Callback)\n}\n"
    ),
}


@pytest.mark.usefixtures("treesitter_go")
@pytest.mark.parametrize("mode", ["new", "reused", "reingest"])
def test_a_go_import_moved_under_unchanged_code_resyncs_its_receiver(
    temp_repo: Path, mode: str
) -> None:
    root = temp_repo / PROJECT
    _materialise(root, _GO_REBOUND)
    assert ("proj.p.p.Apply", "proj.a.a.Callback") in _flow_edges(root)
    site = _GO_REBOUND["q/q.go"].replace('h "example.com/m/a"', 'h "example.com/m/b"')

    got = _late_flow_sync(root, {"q/q.go": site}, mode)

    assert got == {"p/p.go", "q/q.go"}, sorted(got)
    edges = _flow_edges(root)
    assert ("proj.p.p.Apply", "proj.b.b.Callback") in edges
    assert ("proj.p.p.Apply", "proj.a.a.Callback") not in edges


_GO_REBOUND_SWAP = {
    "go.mod": _GO_WRAP["go.mod"],
    "p/p.go": _GO_APPLY["p/p.go"],
    "a/a.go": "package a\n\nfunc Callback() int { return 1 }\n",
    "b/b.go": "package b\n\nfunc Callback() int { return 2 }\n",
    "q/q.go": (
        'package q\n\nimport (\n\th "example.com/m/a"\n\tother "example.com/m/b"\n'
        '\t"example.com/m/p"\n)\n\n'
        "var Saved func() int\n\n"
        "func Use() int {\n\tSaved = other.Callback\n\treturn p.Apply(h.Callback)\n}\n"
    ),
}


@pytest.mark.usefixtures("treesitter_go")
@pytest.mark.parametrize("mode", ["new", "reused", "reingest"])
def test_swapped_go_import_aliases_with_saved_reference_resync_receiver(
    temp_repo: Path, mode: str
) -> None:
    # CodeRabbit Major on PR #3986: Use already references b.Callback in an
    # assignment while passing a.Callback to p.Apply. Swapping the aliases must
    # still re-walk Apply so its flow edge moves from a.Callback to b.Callback,
    # while a comment-only edit does not re-walk Apply.
    root = temp_repo / PROJECT
    _materialise(root, _GO_REBOUND_SWAP)
    assert ("proj.p.p.Apply", "proj.a.a.Callback") in _flow_edges(root)

    commented = _GO_REBOUND_SWAP["q/q.go"] + "\n// comment only\n"
    got_comment = _late_flow_sync(root, {"q/q.go": commented}, mode)
    assert got_comment == {"q/q.go"}, sorted(got_comment)

    swapped = commented.replace('h "example.com/m/a"', 'h "example.com/m/b"').replace(
        'other "example.com/m/b"', 'other "example.com/m/a"'
    )
    got_swap = _late_flow_sync(root, {"q/q.go": swapped}, mode)
    assert got_swap == {"p/p.go", "q/q.go"}, sorted(got_swap)
    edges = _flow_edges(root)
    assert ("proj.p.p.Apply", "proj.b.b.Callback") in edges
    assert ("proj.p.p.Apply", "proj.a.a.Callback") not in edges


_GO_RECEIVER_RETARGET = {
    "go.mod": _GO_WRAP["go.mod"],
    "a/a.go": "package a\n\nfunc Apply(fn func() int) int {\n\treturn fn()\n}\n",
    "b/b.go": (
        "package b\n\nfunc Apply(fn func() int) int {\n\treturn fn()\n}\n\n"
        "func Run(fn func() int) int {\n\treturn fn()\n}\n"
    ),
    "h/h.go": "package h\n\nfunc Callback() int { return 1 }\n",
    "q/q.go": (
        'package q\n\nimport (\n\trun "example.com/m/a"\n\t"example.com/m/h"\n)\n\n'
        "func Use() int {\n\treturn run.Apply(h.Callback)\n}\n"
    ),
}


@pytest.mark.usefixtures("treesitter_go")
@pytest.mark.parametrize("mode", ["new", "reused", "reingest"])
def test_go_receiver_import_change_moves_flow_edge_between_receivers(
    temp_repo: Path, mode: str
) -> None:
    # Greptile P1 on PR #3986: keeping `run.Apply(h.Callback)` unchanged while
    # moving `run` from package `a` to `b` must re-walk both `a.Apply` and
    # `b.Apply` so the flow edge moves cleanly from `a.Apply` to `b.Apply`.
    root = temp_repo / PROJECT
    _materialise(root, _GO_RECEIVER_RETARGET)
    assert ("proj.a.a.Apply", "proj.h.h.Callback") in _flow_edges(root)

    retargeted = _GO_RECEIVER_RETARGET["q/q.go"].replace(
        'run "example.com/m/a"', 'run "example.com/m/b"'
    )
    got = _late_flow_sync(root, {"q/q.go": retargeted}, mode)

    assert got == {"a/a.go", "b/b.go", "q/q.go"}, sorted(got)
    edges = _flow_edges(root)
    assert ("proj.b.b.Apply", "proj.h.h.Callback") in edges
    assert ("proj.a.a.Apply", "proj.h.h.Callback") not in edges


@pytest.mark.usefixtures("treesitter_go")
@pytest.mark.parametrize("mode", ["new", "reused", "reingest"])
def test_go_moved_handoff_refreshes_old_and_new_receivers(
    temp_repo: Path, mode: str
) -> None:
    # Greptile P1 on PR #3986: changing `a.Apply(h.Callback)` to
    # `b.Run(h.Callback)` keeps handing `h.Callback` on, so the sync must still
    # refresh `a/a.go` to drop the stale `a.Apply -> h.Callback` edge.
    root = temp_repo / PROJECT
    initial = {
        **_GO_RECEIVER_RETARGET,
        "q/q.go": (
            'package q\n\nimport (\n\t"example.com/m/a"\n\t"example.com/m/b"\n'
            '\t"example.com/m/h"\n)\n\n'
            "var _ = b.Run\n\n"
            "func Use() int {\n\treturn a.Apply(h.Callback)\n}\n"
        ),
    }
    _materialise(root, initial)
    assert ("proj.a.a.Apply", "proj.h.h.Callback") in _flow_edges(root)

    moved = initial["q/q.go"].replace("a.Apply(h.Callback)", "b.Run(h.Callback)")
    got = _late_flow_sync(root, {"q/q.go": moved}, mode)

    assert got == {"a/a.go", "b/b.go", "q/q.go"}, sorted(got)
    edges = _flow_edges(root)
    assert ("proj.b.b.Run", "proj.h.h.Callback") in edges
    assert ("proj.a.a.Apply", "proj.h.h.Callback") not in edges


# Two functions sharing the simple name `run` invoke position 0 under
# different parameter names (`cb` vs `fn`): both keyword names must be kept so
# `wrap` forwarding via `run(fn=cb)` brings in `entry.py`.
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
    real_read_bytes = Path.read_bytes

    def fail_on_registry(self: Path) -> bytes:
        if self.resolve() == registry_path:
            raise PermissionError("receiver temporarily unreadable")
        return real_read_bytes(self)

    monkeypatch.setattr(Path, "read_bytes", fail_on_registry)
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
