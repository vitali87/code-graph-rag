"""The callable-flow closure's read of a Go file on the engine against
py-tree-sitter's (`rust/cgr_graph_rs/src/engine/go/flow_scan.rs`).

A sync with Go on the engine reads the Go files its closure meets there,
in a batch on the engine's pool, where it read each through py-tree-sitter
(`FileFlowFunctions`), which stays the reference. Each source below is read
both ways and the two must match field for field: every function's
parameters, the ones it calls, the calls it forwards one to and the names
it returns; the types it declares; and what its calls hand on, the
factories it calls the result of and the locals it assigns from a call.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path

import pytest
from tree_sitter import Language, QueryCursor

from codebase_rag import constants as cs
from codebase_rag import engine_frame, go_engine, index_engine
from codebase_rag.checkout_state import state_file
from codebase_rag.config import settings
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.index_engine import parse_index_engine
from codebase_rag.parser_loader import load_parsers
from codebase_rag.parsers import callable_flow_scope as scope
from codebase_rag.parsers.callable_flow_scope import (
    FileFlowFunctions,
    engine_file_flow,
)
from codebase_rag.parsers.utils import sorted_captures
from codebase_rag.types_defs import EngineFlowScan
from codebase_rag.utils.source_encoding import grammar_bytes
from evals.cgr_graph import _StatefulIngestor

# Python's Go grammar, which only the treesitter-full extra installs: the
# Python scan this file compares the engine's with parses through it.
tree_sitter_go = pytest.importorskip("tree_sitter_go")

_GO = cs.SupportedLanguage.GO


def _reads_go_flow() -> bool:
    made = engine_frame.engine()
    return made is not None and hasattr(made, cs.EG_RUST_GO_FLOW_SCANS)


pytestmark = pytest.mark.skipif(
    not _reads_go_flow(), reason="cgr_graph_rs without the Go flow scan is installed"
)

_SOURCES = {
    "invoked": (
        "package p\n\n"
        "func run(ctx int, cb func(), _ int, _ int) { cb() }\n"
        "func twice(cb func(), cb2 func()) { cb(); cb2() }\n"
        "func none() {}\n"
    ),
    "shadowed in a closure": (
        "package p\n\n"
        "func outer(cb func()) {\n"
        "\tgo func(cb func()) { cb() }(nil)\n"
        "\tfunc() { cb() }()\n"
        "}\n"
    ),
    "forwards": (
        "package p\n\n"
        "func wrap(ctx int, cb func()) {\n"
        "\treg.Run(ctx, cb)\n"
        "\trun(/* first */ cb, ctx)\n"
        "\t(get())(cb)\n"
        "\tm[k](cb)\n"
        "\trun(cb...)\n"
        "}\n"
        "func (s *S) Method(cb func()) { s.inner.run(cb) }\n"
        "func dup(cb func(), cb func()) { run(cb) }\n"
    ),
    "returns": (
        "package p\n\n"
        "func a() func() { return invoke }\n"
        "func b() (func(), error) { return invoke, nil }\n"
        "func c() func() { return r.run }\n"
        "func d() func() { return make() }\n"
        "func e() func() { return /* why */ invoke }\n"
        "func f() func() {\n"
        "\tg := func() func() { return inner }\n"
        "\ttype T struct{}\n"
        "\treturn g()\n"
        "}\n"
        "func h() (x int) { return }\n"
    ),
    "types": (
        "package p\n\n"
        "type (\n\tA struct{}\n\tB = A\n)\n"
        "type I interface{ M() }\n"
        "func f() { type Local int }\n"
    ),
    "calls": (
        "package p\n\n"
        "func a(t T) {\n"
        "\tcleanup := setup(t)\n"
        "\tdefer cleanup()\n"
        "\tx, y := pair(), other()\n"
        "\tz, w := both()\n"
        "\tf := pkg.Factory()\n"
        "\tf(handler)\n"
        "\tv := 3\n"
        "\trun(1, handler, func() {}, obj.method, &obj, v)\n"
        "\tpkg.Do(x, y, z, w)\n"
        "}\n"
    ),
    "broken": "package p\n\nfunc a( { run(cb) }\nfunc b(cb func()) { cb() }\n",
}


def _python(source: bytes) -> FileFlowFunctions:
    _parsers, queries = load_parsers()
    held = queries[_GO]
    root = held[cs.KEY_PARSER].parse(grammar_bytes(source, _GO, Path("x.go"))).root_node
    functions = sorted_captures(QueryCursor(held[cs.QUERY_FUNCTIONS]), root)
    classes = sorted_captures(QueryCursor(held[cs.QUERY_CLASSES]), root)
    return FileFlowFunctions(
        functions.get(cs.CAPTURE_FUNCTION, ()),
        _GO,
        root,
        class_nodes=classes.get(cs.CAPTURE_CLASS, ()),
    )


def _fields(flow: FileFlowFunctions) -> tuple[object, ...]:
    return (
        flow.functions,
        flow.classes,
        flow.calls,
        flow.has_closure_calls,
    )


@pytest.mark.parametrize("name", sorted(_SOURCES))
def test_the_engine_reads_a_go_file_as_py_tree_sitter_does(name: str) -> None:
    source = _SOURCES[name].encode()

    (read,) = go_engine.go_flow_scans([source])

    assert read is not None
    assert _fields(engine_file_flow(read, _GO)) == _fields(_python(source))


def test_a_wide_source_is_read_as_the_grammar_is_handed_it() -> None:
    # A UTF-16 file with its mark, re-encoded as UTF-8 for the grammar
    # (`grammar_bytes`, #3153).
    source = "﻿package p\n\nfunc run(cb func()) { cb() }\n".encode("utf-16-le")

    (read,) = go_engine.go_flow_scans([source])

    assert read is not None
    flow = engine_file_flow(read, _GO)
    assert _fields(flow) == _fields(_python(source))
    assert [fn.name for fn in flow.functions] == ["run"]


def test_a_batch_keeps_its_order() -> None:
    sources = [_SOURCES[name].encode() for name in sorted(_SOURCES)]

    read = go_engine.go_flow_scans(sources)

    assert [
        _fields(engine_file_flow(each, _GO)) for each in read if each is not None
    ] == [_fields(_python(source)) for source in sources]


def test_the_go_grammar_has_none_of_the_other_languages_forms() -> None:
    # The engine reads only Go's forms; Python's scan names every flow
    # language's, and those it reads for the others must be ones the Go
    # grammar never builds, or the two would part.
    go = Language(tree_sitter_go.language())
    others = {
        *(kind for kind in scope._CALLS if kind != cs.TS_CALL_EXPRESSION),
        *(kind for kind in scope._MEMBERS if kind != cs.TS_SELECTOR_EXPRESSION),
        *(kind for kind in scope._RETURNED if kind not in scope._MEMBERS),
        *(kind for kind in scope._FUNCTION_LITERALS if kind != cs.TS_GO_FUNC_LITERAL),
        *(kind for kind in scope._BINDINGS if kind != cs.TS_GO_SHORT_VAR_DECLARATION),
        *cs.TS_CAST_WRAPPER_TYPES,
        cs.TS_PY_KEYWORD_ARGUMENT,
        cs.TS_PY_DECORATED_DEFINITION,
    } - {cs.TS_PY_IDENTIFIER}

    assert {
        kind
        for kind in others
        if go.id_for_node_kind(kind, True) is not None
        or go.id_for_node_kind(kind, False) is not None
    } == set()


# registry.go invokes its parameter and plugins.go hands it a function;
# box.go's factory is the closure call's (`f := box.New(); f(cb)`), and
# reader.go calls only what invokes nothing. util.go is what the sync edits.
_FLOW_REPO = {
    "go.mod": "module example.com/m\n\ngo 1.21\n",
    "util/util.go": "package util\n\nfunc Log(msg string) {}\n",
    "registry/registry.go": (
        'package registry\n\nimport "example.com/m/util"\n\n'
        "func RunCallback(fn func() int) int {\n"
        '\tutil.Log("running")\n'
        "\treturn fn()\n}\n\n"
        "func Wrap(fn func() int) int {\n\treturn RunCallback(fn)\n}\n\n"
        'func Describe() string {\n\treturn "registry"\n}\n'
    ),
    "plugins/plugins.go": (
        'package plugins\n\nimport "example.com/m/registry"\n\n'
        "func onStart() int {\n\treturn 1\n}\n\n"
        "func Main() int {\n\treturn registry.Wrap(onStart)\n}\n"
    ),
    "box/box.go": (
        'package box\n\nimport "example.com/m/util"\n\n'
        "func New() func(func() int) int {\n"
        '\tutil.Log("new")\n'
        "\treturn invoke\n}\n\n"
        "func invoke(cb func() int) int {\n\treturn cb()\n}\n"
    ),
    "user/user.go": (
        'package user\n\nimport "example.com/m/box"\n\n'
        "func one() int {\n\treturn 1\n}\n\n"
        "func Use() int {\n\tf := box.New()\n\treturn f(one)\n}\n"
    ),
    "reader/reader.go": (
        'package reader\n\nimport "example.com/m/registry"\n\n'
        "func Show() string {\n\treturn registry.Describe()\n}\n"
    ),
}


@pytest.fixture
def go_on_the_engine(monkeypatch: pytest.MonkeyPatch) -> None:
    if _GO not in load_parsers()[0]:
        pytest.skip("go parser not available")
    monkeypatch.setattr(settings, "GO_FRONTEND", cs.GoFrontend.TREESITTER)
    monkeypatch.setattr(index_engine, "PREVIEW", frozenset({_GO}))


def _on_the_engine(root: Path, store: _StatefulIngestor) -> GraphUpdater:
    parsers, queries = load_parsers()
    return GraphUpdater(
        ingestor=store,
        repo_path=root,
        parsers=parsers,
        queries=queries,
        project_name="demo",
        skip_embeddings=True,
        index_engine=parse_index_engine(f"{_GO}=rust"),
    )


@pytest.mark.usefixtures("go_on_the_engine")
def test_a_sync_reads_its_go_files_on_the_engine_and_plans_as_python_does(
    temp_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The same sync twice over one graph, the second with the engine's read
    # taken away so every Go file is read through py-tree-sitter: the two
    # re-parse the same files, and the engine read each in a batch.
    root = temp_repo / "demo"
    for rel, text in _FLOW_REPO.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text, encoding="utf-8")
    edit = {"util/util.go": _FLOW_REPO["util/util.go"] + "// edited\n"}
    planned: dict[str, set[str]] = {}
    for reader in ("engine", "python"):
        store = _StatefulIngestor()
        _on_the_engine(root, store).run(force=True)
        cache_mtime = state_file(root, cs.HASH_CACHE_FILENAME).stat().st_mtime
        for rel, text in edit.items():
            (root / rel).write_text(text, encoding="utf-8")
            os.utime(root / rel, (cache_mtime + 1, cache_mtime + 1))
        batches: list[int] = []
        read = go_engine.go_flow_scans

        def counted(sources: Sequence[bytes]) -> list[EngineFlowScan | None]:
            batches.append(len(sources))
            return read(sources)

        monkeypatch.setattr(go_engine, "go_flow_scans", counted)
        if reader == "python":
            monkeypatch.setattr(
                GraphUpdater, "_scan_flow_files", lambda self, entries, known: None
            )
        synced = _on_the_engine(root, store)
        synced.run()
        planned[reader] = set(synced._reparsed_file_keys)
        assert (sum(batches) > 0) == (reader == "engine"), batches
        for rel, text in edit.items():
            (root / rel).write_text(_FLOW_REPO[rel], encoding="utf-8")

    assert planned["engine"] == planned["python"]
    assert {
        "util/util.go",
        "registry/registry.go",
        "plugins/plugins.go",
        "box/box.go",
        "user/user.go",
    } <= planned["engine"]
