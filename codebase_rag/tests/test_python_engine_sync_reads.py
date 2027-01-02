"""What a sync and a re-ingest judge Python files by before they re-parse any,
read on the engine against what py-tree-sitter's trees say: the callable-flow
closure's read of a file (`rust/cgr_graph_rs/src/engine/py/flow_scan.rs`), as
`test_js_ts_flow_scan.py` compares JS/TS's, and the fingerprint of what a file
shows to its callers (`Engine.python_interfaces`).

On the preview both are read in batches on the engine's pool. Each source below
is read both ways and the two must match field for field.
"""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from pathlib import Path

import pytest
from tree_sitter import Node, QueryCursor

from codebase_rag import constants as cs
from codebase_rag import index_engine, python_engine
from codebase_rag.parser_loader import load_parsers
from codebase_rag.parsers.callable_flow_scope import (
    FileFlowFunctions,
    python_file_flow,
)
from codebase_rag.parsers.interface_fingerprint import interface_fingerprint
from codebase_rag.parsers.utils import sorted_captures
from codebase_rag.tests.engine_modes import not_compared
from codebase_rag.tests.js_ts_calls_harness import damaged, written_repo
from codebase_rag.tests.python_callbacks_corpus import generated_callback_sources
from codebase_rag.tests.python_engine_corpus import written_snippets
from codebase_rag.tests.test_go_engine_incremental import (
    Synced,
    _assert_engines_agree,
)
from codebase_rag.types_defs import PythonFlowScan
from codebase_rag.utils.source_encoding import grammar_bytes

PYTHON = cs.SupportedLanguage.PYTHON
_SEEDS = (8301, 8302)
_GENERATED = 40
_DAMAGED = 400
# How many differences a failure shows.
_SHOWN = 3

_SOURCES = {
    "invoked.py": (
        "def run(ctx, cb, *rest, **named): cb(); rest()\n"
        "def twice(cb, cb2): cb(); cb2()\n"
        "def shadowed(cb):\n    def inner(cb): cb()\n    cb = 1\n    cb()\n"
        "def deep(cb):\n    def inner(): cb()\n    return inner\n"
        "def default(a=1, *, cb: 'Fn' = None): cb()\n"
        "class Box:\n    def open(self, cb): cb()\n"
        "    @classmethod\n    def made(cls, cb): cb()\n"
        "    @staticmethod\n    def still(cb): cb()\n"
        "async def later(cb): await cb()\n"
        "def none(): pass\n"
        "one = lambda cb: cb()\n"
    ),
    "forwards.py": (
        "def wrap(ctx, cb, cb2=None):\n"
        "    reg.run(ctx, cb); run(cb, fn=ctx); run(fn=cb)  # cb\n"
        "    run(  # first\n        cb, ctx)\n"
        "    get()(cb); held[1](cb); run(*cb); run(**cb); self.a.run(cb)\n"
        "    run(cb.call, cb(), (cb), lambda: cb); run(=cb); run(fn=)\n"
        "    def inner(): run(cb2)\n"
        "    class T:\n        def m(self): run(cb2)\n"
        "def dup(cb, cb): run(cb)\n"
        "def bare(): run(cb)\n"
    ),
    "aliases.py": (
        "from registry import run_callback as invoke, plain\n"
        "import a.b.run as dotted, c as d\n"
        "def go(cb):\n"
        "    invoke(cb); dotted(cb); plain(cb); d.run(cb)\n"
        "    return invoke\n"
        "def made(): return dotted()\n"
        "def late():\n    from x import y as z\n    return z\n"
    ),
    "returns.py": (
        "def a(): return invoke\n"
        "def b(): return (invoke)\n"
        "def c(): return r.run\n"
        "def d(): return make()\n"
        "def e(): return r.make()\n"
        "def f(): return make()()\n"
        "def g():\n    def h(): return inner\n    class T:\n        def i(self): return own\n    return h\n"
        "def j():\n    @deco\n    def k(): return inner\n    return one if x else two\n"
        "def l():\n    if x: return one\n    return two, three\n"
        "def m(): return\n"
        "def n(): yield one\n"
        "def o(): return await_(x)\n"
    ),
    "calls.py": (
        "clean = setup(1); clean()\n"
        "def f():\n    g = api.make(); g(handler); v = 3; v()\n"
        "def outer():\n    made = factory()\n    def inner(): made(one)\n    return inner\n"
        "def apart(): lone = factory2()\n"
        "def elsewhere(): lone()\n"
        "run(1, handler, lambda: 1, obj.method, *args, **named, fn=handler, at=lambda: 2)\n"
        "make()(handler); r.make()()(handler); held[0]()(one)\n"
        "a, b = pick(); a(); self.c = pick(); d: Fn = pick(); d()\n"
        "e = f = pick(); e(); f(); g += pick(); (h := pick())(); h()\n"
        "spec.handler(); self.a.b(one); pick().act(two)\n"
    ),
    "classes.py": (
        "class Job:\n"
        "    def __init__(self, fn, *, at=None, **rest):\n"
        "        self.fn = fn; self._at = at\n"
        "        def later(): self.no = fn\n"
        "        if x: self.kept = at\n"
        "    def run(self): self.fn(); self.rest(); self.kept(); self.a.b()\n"
        "class Row(NamedTuple):\n    size: int\n    act: Fn = None\n    other = 1\n"
        "    def go(self): self.act()\n"
        "class Bare:\n    def __init__(self): pass\n"
        "class Decorated:\n    @wraps\n    def __init__(self, fn): self.held = fn\n"
        "    class Inner:\n        def __init__(self, cb): self.cb = cb\n"
        "        def run(self): self.cb(); self.held()\n"
        "    def run(self): self.held()\n"
        "class Plain: pass\n"
        "def hold():\n    class Local:\n        def __init__(self, fn): self.fn = fn\n"
        "        def run(self): self.fn()\n"
        "class Job:\n    def __init__(self, again): self.again = again\n"
        "    def run(self): self.again()\n"
    ),
    "broken.py": (
        "def a( cb): run(cb\ndef b(cb): cb()\nclass C(\n    def __init__(self, fn): self.fn = fn\n"
        "x = f(; x(\n"
    ),
    "empty.py": "",
}


def _parsed(source: bytes) -> Node:
    parser = load_parsers()[1][PYTHON][cs.KEY_PARSER]
    assert parser is not None
    return parser.parse(grammar_bytes(source, PYTHON, Path("a.py"))).root_node


def _python(root: Node) -> FileFlowFunctions:
    held = load_parsers()[1][PYTHON]
    functions = sorted_captures(QueryCursor(held[cs.QUERY_FUNCTIONS]), root)
    classes = sorted_captures(QueryCursor(held[cs.QUERY_CLASSES]), root)
    return FileFlowFunctions(
        functions.get(cs.CAPTURE_FUNCTION, ()),
        PYTHON,
        root,
        class_nodes=classes.get(cs.CAPTURE_CLASS, ()),
    )


def _engine(sources: Mapping[str, bytes]) -> list[FileFlowFunctions]:
    flows: list[FileFlowFunctions] = []
    for scan in python_engine.python_flow_scans(Path(), list(sources.items())):
        assert scan is not None
        flows.append(python_file_flow(scan))
    return flows


def _differences(python: FileFlowFunctions, engine: FileFlowFunctions) -> list[str]:
    return [
        f"{name}:\n  python {expected}\n  engine {found}"
        for name, expected, found in (
            ("functions", python.functions, engine.functions),
            ("classes", python.classes, engine.classes),
            ("constructors", python.ctor_specs, engine.ctor_specs),
            ("calls", python.calls, engine.calls),
        )
        if expected != found
    ]


def _assert_same(sources: Mapping[str, str]) -> int:
    """How many functions the two read alike in the files of `sources`."""
    encoded = {name: text.encode() for name, text in sources.items()}
    roots = {name: _parsed(source) for name, source in encoded.items()}
    interfaces = python_engine.python_interfaces(Path(), list(encoded.items()))
    shown = [interface_fingerprint(root, PYTHON) for root in roots.values()]
    assert [name for name, a, b in zip(encoded, shown, interfaces) if a != b] == []
    differ: list[str] = []
    read = 0
    for (name, source), engine in zip(encoded.items(), _engine(encoded), strict=True):
        python = _python(roots[name])
        read += len(python.functions)
        differ += [
            f"{name}: {difference}\n{source!r}"
            for difference in _differences(python, engine)
        ]
    assert not differ, f"{len(differ)} differ:\n" + "\n".join(differ[:_SHOWN])
    return read


@pytest.mark.parametrize("name", _SOURCES)
def test_the_engine_reads_a_file_as_py_tree_sitter_does(name: str) -> None:
    _assert_same({name: _SOURCES[name]})


def _numbered(sources: Sequence[str]) -> dict[str, str]:
    return {f"s{index}.py": text for index, text in enumerate(sources)}


def test_on_every_source_the_tests_write() -> None:
    assert _assert_same(_numbered(written_snippets())) > 5_000


@pytest.mark.parametrize("seed", _SEEDS)
def test_on_generated_files(seed: int) -> None:
    sources = generated_callback_sources(random.Random(seed), _GENERATED)
    assert _assert_same(sources) > 200


def test_on_damaged_sources() -> None:
    rng = random.Random(_SEEDS[0])
    sources = rng.sample(written_snippets(), _DAMAGED)
    assert _assert_same(_numbered([damaged(rng, text) for text in sources]))


@pytest.mark.parametrize(
    ("source", "names"),
    [
        ("# -*- coding: latin-1 -*-\ndef run(é): é()\n".encode("latin-1"), ["run"]),
        ("# coding: cp1251\ndef run(д, cb): go(д)\n".encode("cp1251"), ["run"]),
        # Python takes no UTF-16 source, so neither read decodes one.
        ("﻿def run(cb): cb()\n".encode("utf-16-le"), []),
        (b"def run(cb): cb('\xff')\ndef cut(cb): cb()\n", ["run", "cut"]),
    ],
    ids=["latin-1", "cp1251", "utf-16", "not utf-8"],
)
def test_a_source_is_decoded_as_the_grammar_is_handed_it(
    source: bytes, names: list[str]
) -> None:
    (flow,) = _engine({"a.py": source})
    (shown,) = python_engine.python_interfaces(Path(), [("a.py", source)])

    root = _parsed(source)
    assert not _differences(_python(root), flow)
    assert shown == interface_fingerprint(root, PYTHON)
    assert [fn.name for fn in flow.functions] == names


# registry.py invokes its parameter and plugins.py hands it a function;
# box.py's factory is the closure call's, job.py keeps what it is made with,
# and reader.py calls only what invokes nothing. util.py is what the sync
# edits.
_FLOW_REPO = {
    "util.py": "def log(text): pass\n",
    "registry.py": (
        "from util import log\n"
        "def run_callback(fn):\n    log('running')\n    return fn()\n"
        "def wrap(fn): return run_callback(fn=fn)\n"
        "def describe(): return 'registry'\n"
    ),
    "plugins.py": (
        "from registry import wrap as hand_on\n"
        "def on_start(): return 1\n"
        "def main(): return hand_on(on_start)\n"
    ),
    "box.py": (
        "from util import log\n"
        "def make():\n    log('new')\n    return invoke\n"
        "def invoke(cb): return cb()\n"
    ),
    "user.py": (
        "from box import make\ndef one(): return 1\ndef use(): return make()(one)\n"
    ),
    "job.py": (
        "from util import log\n"
        "class Job:\n    def __init__(self, fn): self._fn = fn\n"
        "    def run(self):\n        log('job')\n        self._fn()\n"
    ),
    "starter.py": (
        "from job import Job\ndef two(): return 2\ndef start(): Job(two).run()\n"
    ),
    "reader.py": "from registry import describe\ndef show(): return describe()\n",
}


@pytest.mark.parametrize("how", ["sync", "re-ingest"])
def test_an_update_reads_its_files_on_the_engine(
    how: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scanned: list[str] = []
    judged: list[str] = []
    scans, interfaces = python_engine.python_flow_scans, python_engine.python_interfaces

    def noted_scans(
        repo_path: Path, sources: Sequence[tuple[str, bytes]]
    ) -> list[PythonFlowScan | None]:
        scanned.extend(path for path, _source in sources)
        return scans(repo_path, sources)

    def noted_interfaces(
        repo_path: Path, sources: Sequence[tuple[str, bytes]]
    ) -> list[str | None]:
        judged.extend(path for path, _source in sources)
        return interfaces(repo_path, sources)

    monkeypatch.setattr(index_engine, "PREVIEW", frozenset({PYTHON}))
    repo = written_repo(tmp_path / "repo", _FLOW_REPO)
    python = Synced(repo, tmp_path / "python", spec=f"{PYTHON}=python")
    rust = Synced(repo, tmp_path / "rust", spec=f"{PYTHON}=rust")
    monkeypatch.setattr(python_engine, "python_flow_scans", noted_scans)
    monkeypatch.setattr(python_engine, "python_interfaces", noted_interfaces)
    # What util.py exports changes, so the files that call into it join; what
    # reader.py does not.
    edit = {
        "util.py": "def log(text, more=None): pass\n",
        "reader.py": f"{_FLOW_REPO['reader.py']}# a line more\n",
    }
    written_repo(repo, edit)

    for synced in (python, rust):
        # What these two runs read, without those `--engine-mode both` adds.
        with not_compared():
            if how == "sync":
                synced.run()
            else:
                synced.reingest(sorted(edit), [])
        assert sorted(judged) == ([] if synced is python else sorted(edit))
        assert bool(scanned) == (synced is rust)

    _assert_engines_agree(python, rust)
    assert rust.held is not None
    assert set(rust.held._reparsed_file_keys) >= set(_FLOW_REPO)
