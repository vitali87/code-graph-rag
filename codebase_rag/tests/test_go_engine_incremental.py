"""Go's incremental runs and the watcher, against a fresh index.

docs/reports/PHASE3_GO.md, section 10 (step 8). A sync and a re-ingest take
Go's index, link and calls from the Rust engine as a full build does. The
engine reads every walked Go file on every run, so nothing of Go is read
back from the graph, and it writes rows for the re-parsed files alone; the
files a sync re-parses beside the Go files it re-parses or deletes come from
the engine's same-folder rule, which the file plan names as dependents: a
changed file's whole folder, and the method owners the graph pairs with an
unchanged one (issue #3781). These tests index a repository, edit it, sync
(or re-ingest) it and compare the project index and the stored graph with a
fresh index of the edited repository, and the file plan with the one
Python's sync made (`_DEPENDENTS`): an edited method beside its receiver's
type, an edited type, a deleted, a new and a moved file, build variants,
`_test` packages, an interface that gains a method, an edit in another
language, callers across packages, an unchanged methods file and an
unchanged types file, #3812's two Go sync fixes, a Go file named after an
unchanged notebook, the type checker on, a re-ingest on a fresh updater and
on the watcher's, and every thread count.
"""

from __future__ import annotations

import json
import random
import shutil
from collections.abc import (
    Collection,
    Generator,
    Iterable,
    Mapping,
    Sequence,
)
from contextlib import ExitStack, contextmanager
from pathlib import Path, PurePosixPath

import pytest
from watchdog.events import FileModifiedEvent

from codebase_rag import constants as cs
from codebase_rag import engine_frame, go_engine, go_sources, graph_updater
from codebase_rag.canonical_graph import canonical, difference
from codebase_rag.capture import ALL_ENABLED, CaptureSelection
from codebase_rag.config import settings
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.index_engine import parse_index_engine
from codebase_rag.parser_loader import load_parsers
from codebase_rag.parsers.string_call import CONFIG_FILENAME as STRING_CALL_CONFIG
from codebase_rag.services import IngestorProtocol
from codebase_rag.services.graph_service import MemgraphIngestor
from codebase_rag.tests.fake_go_toolchain import needs_go_type_checker
from codebase_rag.tests.test_go_engine_calls import _out_of_reach_at_stage_7
from codebase_rag.tests.test_go_engine_index import _embedded_graph
from codebase_rag.tests.test_realtime_debounce import ManualTimer
from codebase_rag.trace.ingest import write_trace_edge
from codebase_rag.trace.resolution import ResolvedFrame
from codebase_rag.types_defs import GoCallParts, ReingestReport, ResultRow
from codebase_rag.watch import CodeChangeEventHandler

L = cs.SupportedLanguage
_PROJECT = "demo"
_FILES = "files.txt"
_INDEX = "index.txt"
_SHOWN = 20
_MODULE = "module example.com/m\n\ngo 1.22\n"

# Each corner: the repository's files, then the edit (None deletes a file).
type Corner = tuple[dict[str, str], dict[str, str | None]]

_TYPE = "package p\n\ntype T struct{ n int }\n\nfunc New() *T { return &T{} }\n"
_METHODS = (
    "package p\n\nfunc (t *T) M() int { return t.n }\n\n"
    "func (t *T) N() int { return t.M() }\n"
)
_IFACE = (
    "package p\n\ntype I interface {\n\tM() int\n}\n\n"
    "func Use(i I) int { return i.M() }\n"
)
_CALLER = (
    'package q\n\nimport "example.com/m/p"\n\n'
    "func Q() int {\n\tt := p.New()\n\treturn t.N() + p.Use(t)\n}\n"
)
_PACKAGE = {"p/t.go": _TYPE, "p/m.go": _METHODS, "p/i.go": _IFACE, "q/q.go": _CALLER}
_CALLBACK_CALLER = (
    'package q\n\nimport "example.com/m/p"\n\nfunc Use() { p.Apply(p.A) }\n'
)
# A package no edit reaches, whose files a sync does not re-parse; its type
# implements `p.I` until an edit gives `I` a method it lacks.
_UNTOUCHED = {
    "z/z.go": "package z\n\ntype Z struct{}\n\nfunc (Z) M() int { return 3 }\n\n"
    "func NewZ() Z { return Z{} }\n"
}

# A package whose files pair only through their types and methods: Box is
# in box.go and its Grow in box_extra.go, Tag and Label are both in tag.go,
# and other.go stands alone. util/util.go, which each such corner edits,
# re-parses one of the pair as its caller (issue #3781).
_UTIL = "package util\n\nfunc Double(n int) int { return n * 2 }\n"
_UTIL_EDITED = {"util/util.go": _UTIL.replace("n * 2", "n + n")}
_BOX = {
    "util/util.go": _UTIL,
    "box/box.go": "package box\n\ntype Box struct{ n int }\n",
    "box/box_extra.go": (
        'package box\n\nimport "example.com/m/util"\n\n'
        "func (b *Box) Grow() int { return util.Double(b.n) }\n"
    ),
    "box/tag.go": (
        'package box\n\ntype Tag struct{}\n\nfunc (t Tag) Label() string { return "t" }\n'
    ),
    "box/other.go": "package box\n\nfunc Other() int { return 1 }\n",
}
# The same package with the caller of util on the type's side.
_BOX_TYPE_CALLS = {
    **_BOX,
    "box/box.go": (
        'package box\n\nimport "example.com/m/util"\n\n'
        "type Box struct{ n int }\n\n"
        "func (b *Box) Size() int { return util.Double(b.n) }\n"
    ),
    "box/box_extra.go": "package box\n\nfunc (b *Box) Grow() int { return b.n }\n",
}
# Two corners of #3812's Go sync fixes. A chain through an interface
# method's result: parsing records none for `CallInstruction.Common`, so a
# fresh index leaves `i.Common().StaticCallee()` unresolved, and a Python
# sync read one back for the unchanged ssa.go. And a chain through a result
# whose type an unchanged file's import names: `pgf.Cursor()` returns
# `inspector.Cursor`, read in parsego/file.go's import map, which Python's
# sync did not restore. Each edit re-parses only the caller, beside util.
_LOG = {"util/util.go": "package util\n\nfunc Log() {}\n"}
_LOG_EDITED = {"util/util.go": _LOG["util/util.go"] + "// edited\n"}
_INTERFACE_CHAIN = {
    **_LOG,
    "ssa/ssa.go": (
        "package ssa\n\ntype CallCommon struct{}\n\n"
        "func (c *CallCommon) StaticCallee() int { return 1 }\n\n"
        "type CallInstruction interface {\n\tCommon() *CallCommon\n}\n"
    ),
    "app/app.go": (
        'package app\n\nimport (\n\t"example.com/m/ssa"\n\t"example.com/m/util"\n)\n\n'
        "func run(i ssa.CallInstruction) int {\n\tutil.Log()\n"
        "\treturn i.Common().StaticCallee()\n}\n"
    ),
}
_IMPORTED_RESULT = {
    **_LOG,
    "inspector/cursor.go": (
        "package inspector\n\ntype Cursor struct{ n int }\n\n"
        "func (c Cursor) Preorder(types ...int) int { return c.n }\n"
    ),
    "parsego/file.go": (
        'package parsego\n\nimport "example.com/m/inspector"\n\n'
        "type File struct{ cursor inspector.Cursor }\n\n"
        "func (pgf *File) Cursor() inspector.Cursor { return pgf.cursor }\n"
    ),
    "server/helper.go": (
        'package server\n\nimport "example.com/m/inspector"\n\n'
        "func first() inspector.Cursor { return inspector.Cursor{} }\n"
    ),
    "server/link.go": (
        "package server\n\nimport (\n"
        '\t"example.com/m/parsego"\n\t"example.com/m/util"\n)\n\n'
        "func links(pgf *parsego.File) int {\n\tutil.Log()\n"
        "\treturn pgf.Cursor().Preorder(1) + first().Preorder(2)\n}\n"
    ),
}

# A call chain across three packages, `q.Q -> box.F -> util.Log`.
_CALLER_CHAIN = {
    **_LOG,
    "box/box.go": (
        'package box\n\nimport "example.com/m/util"\n\nfunc F() {\n\tutil.Log()\n}\n'
    ),
    "q/q.go": 'package q\n\nimport "example.com/m/box"\n\nfunc Q() {\n\tbox.F()\n}\n',
}


# c.go hands Run, in a package of its own, first Old, then New.
_CALLER_OF_RUN = (
    'package c\n\nimport (\n\t"example.com/m/h"\n\t"example.com/m/it"\n)\n\n'
    "func Main() int { return it.Run(h.Old) }\n"
)
_CALLBACK_CHANGED: Corner = (
    {
        "it/it.go": "package it\n\nfunc Run(fn func() int) int {\n\treturn fn()\n}\n",
        "h/h.go": (
            "package h\n\nfunc Old() int { return 1 }\n\nfunc New() int { return 2 }\n"
        ),
        "c/c.go": _CALLER_OF_RUN,
    },
    {"c/c.go": _CALLER_OF_RUN.replace("h.Old", "h.New")},
)


def _notebook(language: str, source: str) -> str:
    return json.dumps(
        {
            "cells": [
                {
                    "cell_type": "code",
                    "metadata": {},
                    "source": [source],
                    "outputs": [],
                    "execution_count": None,
                }
            ],
            "metadata": {
                "kernelspec": {"language": language, "name": language.lower()},
                "language_info": {"name": language},
            },
            "nbformat": 4,
            "nbformat_minor": 5,
        }
    )


# A Go file named after a notebook beside it: a Python notebook claims its
# module before the Go file, one of another language claims none (#3944
# review). Each edit re-parses only the Go file.
_NOTEBOOK_GO = "package m\n\nfunc Plot() int { return 1 }\n"
_NOTEBOOK_GO_EDITED = {"analysis.ipynb.go": _NOTEBOOK_GO + "\n// edited\n"}

# A dispatcher `.cgr.toml` declares; no corner calls it, so it changes no
# edge.
_STRING_CALLS = '[[string_calls]]\ncallee = "callProc"\narg_index = 0\n'

# An import without an alias goes by its package's name, which its folder's
# files declare (#4435).
_QUEUE = "package queue\n\nfunc Open() int { return 1 }\n"
_QUEUE_CALLER = (
    'package m\n\nimport "example.com/m/go-queue"\n\n'
    "func Run() int { return queue.Open() }\n"
)
_QUEUES = {"go-queue/queue.go": _QUEUE, "m/m.go": _QUEUE_CALLER}
_NOT_YET_QUEUE = _QUEUE.replace("package queue", "package old")

_HOOKS = {
    "go.mod": "module example.com/m\n",
    "p/hook.go": "package p\n\nfunc f() {}\n\nfunc g() {}\n\nvar Hook = f\n",
    "p/run.go": "package p\n\nfunc Run() { Hook() }\n",
    "q/r.go": (
        'package q\n\nimport "example.com/m/p"\n\nvar Again = p.Hook\n\n'
        "func R() {\n\tp.Hook()\n\tAgain()\n}\n"
    ),
}

SYNC_CORNERS: dict[str, Corner] = {
    "method_beside_its_type": (
        _PACKAGE,
        {
            "p/m.go": (
                "package p\n\nfunc (t *T) M() int { return t.n + 1 }\n\n"
                "func (t *T) N() int { return t.M() * 2 }\n\n"
                "func (t T) V() {}\n"
            )
        },
    ),
    "type_edited": (
        _PACKAGE,
        {"p/t.go": _TYPE + "\ntype U struct{ T }\n\nfunc (u U) M() int { return 0 }\n"},
    ),
    "deleted_file": (_PACKAGE, {"p/m.go": None}),
    # A package variable's function is an edge to it, until another file of
    # the package assigns to the variable (issue #3931).
    "package_var_assigned": (
        _HOOKS,
        {
            "p/run.go": "package p\n\nfunc Run() { Hook() }\n\nfunc init() { Hook = g }\n"
        },
    ),
    "package_var_assigned_in_a_new_file": (
        {rel: text for rel, text in _HOOKS.items() if rel != "q/r.go"},
        {"p/init.go": "package p\n\nfunc init() { Hook = g }\n"},
    ),
    "package_var_retargeted": (
        _HOOKS,
        {"p/hook.go": _HOOKS["p/hook.go"].replace("Hook = f", "Hook = g")},
    ),
    "package_var_no_longer_assigned": (
        {**_HOOKS, "p/init.go": "package p\n\nfunc init() { Hook = g }\n"},
        {"p/init.go": None},
    ),
    "package_renamed_to_what_its_importer_calls": (
        {**_QUEUES, "go-queue/queue.go": _NOT_YET_QUEUE},
        {"go-queue/queue.go": _QUEUE},
    ),
    # queue.go, beside the folder queue, is the module the folder's name names.
    "package_renamed_beside_a_file_of_its_folders_name": (
        {
            "queue.go": "package m\n\nfunc Root() {}\n",
            "queue/q.go": "package old\n\nfunc Open() int { return 1 }\n",
            "m/m.go": _QUEUE_CALLER.replace("go-queue", "queue").replace(
                "queue.Open", "jobs.Open"
            ),
        },
        {"queue/q.go": "package jobs\n\nfunc Open() int { return 1 }\n"},
    ),
    "package_renamed_away_from_what_its_importer_calls": (
        _QUEUES,
        {"go-queue/queue.go": _NOT_YET_QUEUE},
    ),
    "importer_of_an_unchanged_renamed_package": (
        _QUEUES,
        {"m/m.go": _QUEUE_CALLER + "\nfunc Again() int { return queue.Open() }\n"},
    ),
    "new_file": (
        _PACKAGE,
        {
            "p/x.go": (
                "package p\n\ntype W struct{}\n\nfunc (W) M() int { return 2 }\n\n"
                "func (t *T) X() *W { return &W{} }\n"
            ),
            "q/r.go": (
                'package q\n\nimport "example.com/m/p"\n\n'
                "func R() int { return p.New().X().M() }\n"
            ),
        },
    ),
    "moved_file": (
        {**_PACKAGE, "p/x.go": "package p\n\nfunc Helper() int { return 1 }\n"},
        {
            "p/x.go": None,
            "q/x.go": "package q\n\nfunc Helper() int { return 1 }\n",
            "q/q.go": _CALLER.replace("p.Use(t)", "Helper()"),
        },
    ),
    "build_variants": (
        {
            "p/a_linux.go": "package p\n\nfunc impl() int { return 1 }\n\ntype T struct{}\n",
            "p/a_windows.go": "package p\n\nfunc impl() int { return 2 }\n\ntype T struct{}\n",
            "p/b.go": "package p\n\nfunc (T) M() int { return impl() }\n",
            "p/c.go": "//go:build darwin\n\npackage p\n\nfunc (T) D() {}\n",
            "p/run.go": "package p\n\nfunc Run(t T) int { return t.M() + impl() }\n",
        },
        {
            "p/a_linux.go": (
                "package p\n\nfunc impl() int { return 3 }\n\ntype T struct{ x int }\n\n"
                "func (T) L() {}\n"
            )
        },
    ),
    "test_packages": (
        {
            "p/x.go": "package p\n\ntype S struct{}\n\nfunc (S) Do() int { return 1 }\n",
            "p/x_test.go": (
                'package p\n\nimport "testing"\n\nfunc helper() S { return S{} }\n\n'
                "func TestDo(t *testing.T) { helper().Do() }\n"
            ),
            "p/ext_test.go": (
                'package p_test\n\nimport (\n\t"testing"\n\n\t"example.com/m/p"\n)\n\n'
                "func TestExt(t *testing.T) { p.S{}.Do() }\n"
            ),
        },
        {
            "p/x.go": (
                "package p\n\ntype S struct{}\n\nfunc (S) Do() int { return 1 }\n\n"
                "func (S) Undo() {}\n"
            )
        },
    ),
    "interface_gains_a_method": (
        _PACKAGE,
        {"p/i.go": _IFACE.replace("\tM() int\n", "\tM() int\n\tGone()\n")},
    ),
    "another_language_only": (
        {**_PACKAGE, "tools/gen.py": "def gen():\n    return 1\n"},
        {
            "tools/gen.py": "def gen():\n    return 2\n\n\ndef more():\n    return gen()\n"
        },
    ),
    "callers_across_packages": (
        _PACKAGE,
        {
            "p/t.go": (
                "package p\n\ntype T struct{ n int }\n\n"
                "func Make() *T { return &T{} }\n"
            ),
            "q/q.go": _CALLER.replace("p.New()", "p.Make()"),
        },
    ),
    "unchanged_methods_file": (_BOX, _UTIL_EDITED),
    "unchanged_types_file": (_BOX_TYPE_CALLS, _UTIL_EDITED),
    "interface_method_chain": (_INTERFACE_CHAIN, _LOG_EDITED),
    "imported_result": (_IMPORTED_RESULT, _LOG_EDITED),
    # `Core.cs`'s `namespace Util` holds `demo.Core.Util.<name>` under Go's
    # module of `Core/Util.go` (#3944 review): Go's `Helper` is its `@line`
    # variant in a fresh index, and a sync moves that line. The unchanged
    # class holds its name through the sync's definition pass (#3948), so
    # the sync names `Helper` as a fresh index does.
    "unchanged_python_notebook": (
        {
            "analysis.ipynb": _notebook("python", "def summarize():\n    return 1\n"),
            "analysis.ipynb.go": _NOTEBOOK_GO,
        },
        _NOTEBOOK_GO_EDITED,
    ),
    "unchanged_r_notebook": (
        {
            "analysis.ipynb": _notebook("R", "x <- 1\n"),
            "analysis.ipynb.go": _NOTEBOOK_GO,
        },
        _NOTEBOOK_GO_EDITED,
    ),
    # c.go re-parses as a caller of the edited d.go and hands positive to
    # Every, whose file the sync leaves alone: the edge Every holds into
    # positive comes back as it was, from where Every calls pred.
    "callback_to_an_unchanged_holder": (
        {
            "it/it.go": (
                "package it\n\nfunc Every(xs []int, pred func(int) bool) bool {\n"
                "\tfor _, x := range xs {\n\t\tif !pred(x) {\n\t\t\treturn false\n"
                "\t\t}\n\t}\n\treturn true\n}\n"
            ),
            "c/c.go": (
                'package c\n\nimport (\n\t"example.com/m/d"\n\t"example.com/m/it"\n)\n\n'
                "func positive(x int) bool { return x > d.Base() }\n\n"
                "func All(xs []int) bool { return it.Every(xs, positive) }\n"
            ),
            "d/d.go": "package d\n\nfunc Base() int { return 0 }\n",
        },
        {"d/d.go": "package d\n\n// edited\nfunc Base() int { return 0 }\n"},
    ),
    # `q.Use` passes `p.A` to `p.Apply`, which invokes it: the callback edge
    # from Apply to A is p's, at Apply's call of `f`. A sync re-parses q
    # alone, so p keeps that edge as its last walk wrote it, and the engine
    # writes no second one without a site beside it (#3975).
    "callback_into_another_package": (
        {
            "p/p.go": "package p\n\nfunc Apply(f func()) { f() }\n\nfunc A() {}\n",
            "q/q.go": _CALLBACK_CALLER,
        },
        {"q/q.go": _CALLBACK_CALLER.replace("func Use", "// edited\nfunc Use")},
    ),
    "held_name": (
        {
            "Core.cs": "namespace Util {\n    public class Helper {}\n}\n",
            "Core/Util.go": (
                "package util\n\nfunc Helper() {}\n\nfunc Use() {\n\tHelper()\n}\n"
            ),
            "Core/x.go": "package util\n\nfunc Other() {\n\tHelper()\n}\n",
        },
        {
            "Core/Util.go": (
                "package util\n\n// moved\nfunc Helper() {}\n\n"
                "func Use() {\n\tHelper()\n}\n"
            ),
        },
    ),
}


# The files a sync re-parses beside the edited ones, as Python's sync planned
# them before Go's rows were the engine's alone.
_DEPENDENTS: dict[str, tuple[str, ...]] = {
    "method_beside_its_type": ("p/i.go", "p/t.go", "q/q.go"),
    "type_edited": ("p/i.go", "p/m.go", "q/q.go"),
    "deleted_file": ("p/i.go", "p/t.go", "q/q.go"),
    "package_var_assigned": ("p/hook.go", "q/r.go"),
    "package_var_assigned_in_a_new_file": ("p/hook.go", "p/run.go"),
    "package_var_retargeted": ("p/run.go", "q/r.go"),
    "package_var_no_longer_assigned": ("p/hook.go", "p/run.go", "q/r.go"),
    "package_renamed_to_what_its_importer_calls": ("m/m.go",),
    "package_renamed_beside_a_file_of_its_folders_name": ("m/m.go",),
    "package_renamed_away_from_what_its_importer_calls": ("m/m.go",),
    "importer_of_an_unchanged_renamed_package": (),
    "new_file": ("p/i.go", "p/m.go", "p/t.go", "q/q.go"),
    "moved_file": ("p/i.go", "p/m.go", "p/t.go"),
    "build_variants": ("p/a_windows.go", "p/b.go", "p/c.go", "p/run.go"),
    "test_packages": ("p/ext_test.go", "p/x_test.go"),
    "interface_gains_a_method": ("p/m.go", "p/t.go", "q/q.go", "z/z.go"),
    "another_language_only": (),
    "callers_across_packages": ("p/i.go", "p/m.go"),
    "unchanged_methods_file": ("box/box.go", "box/box_extra.go"),
    "unchanged_types_file": ("box/box.go", "box/box_extra.go"),
    "interface_method_chain": ("app/app.go",),
    "imported_result": ("server/link.go",),
    "unchanged_python_notebook": (),
    "unchanged_r_notebook": (),
    "callback_to_an_unchanged_holder": ("c/c.go",),
    "callback_into_another_package": (),
    "held_name": ("Core.cs", "Core/x.go"),
}


@pytest.fixture(autouse=True)
def _without_the_type_checker(monkeypatch: pytest.MonkeyPatch) -> None:
    # The names decide on these; the type checker's own case follows.
    monkeypatch.setattr(settings, "GO_FRONTEND", cs.GoFrontend.TREESITTER)


def _write(repo: Path, files: Mapping[str, str | None]) -> None:
    for rel, text in files.items():
        path = repo / rel
        if text is None:
            path.unlink()
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding=cs.ENCODING_UTF8)


def _repo(root: Path, files: Mapping[str, str]) -> Path:
    _write(root, {"go.mod": _MODULE, **_UNTOUCHED, **files})
    return root


def _lines(path: Path) -> list[str]:
    return (
        path.read_text(encoding=cs.ENCODING_UTF8).splitlines() if path.is_file() else []
    )


class Synced:
    """A repository indexed afresh into a scratch graph, then synced or
    re-ingested as the test edits it: the updater of its last run, and the
    file plan, project index and stored graph that run left, each as lines
    (no hand-off file after a re-ingest, which writes none).

    Each run opens the graph and makes an updater afresh, as `cgr` does;
    given `held_open`, the graph stays open on it and one updater makes every
    run, as the watcher and the MCP server hold theirs. `spec` selects the
    engines, for the languages two engines index; without it the runs take
    the configured selection."""

    def __init__(
        self,
        repo: Path,
        scratch: Path,
        held_open: ExitStack | None = None,
        spec: str | None = None,
    ) -> None:
        self.parsers, self.queries = load_parsers()
        if L.GO not in self.parsers:
            pytest.skip("go parser not available")
        self.repo = repo
        self.scratch = scratch
        self.spec = spec
        self.held: GraphUpdater | None = None
        self._held_open = held_open
        self.run(force=True)

    def _new(self, ingestor: MemgraphIngestor) -> GraphUpdater:
        return GraphUpdater(
            ingestor=ingestor,
            repo_path=self.repo,
            parsers=self.parsers,
            queries=self.queries,
            project_name=_PROJECT,
            skip_embeddings=True,
            state_dir=self.scratch / "state",
            handoff_dir=self.scratch / "handoffs",
            index_engine=None if self.spec is None else parse_index_engine(self.spec),
        )

    @contextmanager
    def _updater(self) -> Generator[GraphUpdater]:
        if self._held_open is None:
            with _embedded_graph(self.scratch / "graph.sqlite") as ingestor:
                self.held = self._new(ingestor)
                yield self.held
                self._read(ingestor)
            return
        if self.held is None:
            ingestor = self._held_open.enter_context(
                _embedded_graph(self.scratch / "graph.sqlite")
            )
            self.held = self._new(ingestor)
        yield self.held
        self._read(self.held.ingestor)

    def _read(self, ingestor: IngestorProtocol) -> None:
        assert isinstance(ingestor, MemgraphIngestor)
        export = json.loads(
            json.dumps(ingestor.export_graph_to_dict(), ensure_ascii=False)
        )
        self.graph = canonical(export, self.repo)
        self.files = _lines(self.scratch / "handoffs" / _FILES)
        self.index = _lines(self.scratch / "handoffs" / _INDEX)

    def run(self, force: bool = False) -> None:
        with self._updater() as updater:
            updater.run(force=force)

    def reingest(self, paths: list[str], deleted: list[str]) -> ReingestReport:
        shutil.rmtree(self.scratch / "handoffs", ignore_errors=True)
        with self._updater() as updater:
            return updater.reingest(paths, deleted)


def _assert_same(expected: list[str], found: list[str], name: str) -> None:
    differs = difference(expected, found)
    assert not differs, (
        f"{name}: {len(differs)} lines differ, - first, + second:\n"
        + "\n".join(differs[:_SHOWN])
    )


def _assert_engines_agree(python: Synced, rust: Synced, fresh: bool = False) -> None:
    """The plans and graphs of two engines agree (JavaScript's and
    TypeScript's tests compare them), and their project indexes after a
    fresh index: after a sync Python's registries hold what it read back from
    the graph and what the re-parsed files reach, the engine's a fresh
    index's, which `_assert_fresh` holds it to."""
    _assert_same(python.files, rust.files, _FILES)
    if fresh:
        _assert_same(python.index, rust.index, _INDEX)
    _assert_same(python.graph, rust.graph, "graph")


def _assert_fresh(synced: Synced, scratch: Path) -> None:
    """The sync left what a fresh index of the edited repository writes (the
    plan apart, which says what the sync re-parsed)."""
    fresh = Synced(synced.repo, scratch, spec=synced.spec)
    _assert_same(fresh.graph, synced.graph, "graph against a fresh index")
    if synced.index:
        _assert_same(fresh.index, synced.index, "index.txt against a fresh index")


class Calls:
    """The call passes the engine handed back, by the unresolved-references
    map of the run that asked."""

    def __init__(self) -> None:
        self.made: list[tuple[dict[str, set[str]], GoCallParts]] = []

    def of(self, updater: GraphUpdater) -> list[GoCallParts]:
        held = updater.factory.import_processor.unresolved_references
        return [found for into, found in self.made if into is held]


@pytest.fixture
def called(monkeypatch: pytest.MonkeyPatch) -> Calls:
    made = Calls()
    real = go_engine.hand_back_calls

    def counted(
        found: GoCallParts,
        unresolved: dict[str, set[str]],
        sink: go_engine.IngestorProtocol,
    ) -> None:
        made.made.append((unresolved, found))
        real(found, unresolved, sink)

    monkeypatch.setattr(go_engine, "hand_back_calls", counted)
    return made


def _walked_go(parts: list[GoCallParts]) -> list[str]:
    return sorted(file.path for found in parts for file in found.files)


def _named(edit: Mapping[str, str | None]) -> tuple[list[str], list[str]]:
    """The files a re-ingest of `edit` names: those written, those deleted."""
    return (
        sorted(rel for rel, text in edit.items() if text is not None),
        sorted(rel for rel, text in edit.items() if text is None),
    )


def _reasons(synced: Synced) -> dict[str, str]:
    """Each file the sync re-parsed, with the reason its plan gives."""
    return {
        line.split("\t")[1]: json.loads(line.split("\t")[2])["reason"]
        for line in synced.files
        if line.startswith("reparse\t")
    }


class TestASyncIsAFreshIndex:
    @pytest.mark.parametrize("corner", sorted(SYNC_CORNERS))
    def test_on_each_corner_of_change_detection(
        self, corner: str, tmp_path: Path, called: Calls
    ) -> None:
        files, edit = SYNC_CORNERS[corner]
        repo = _repo(tmp_path / "repo", files)
        rust = Synced(repo, tmp_path / "rust")
        edited = {
            rel: "changed" if rel in files else "new"
            for rel, text in edit.items()
            if text is not None
        }

        _write(repo, edit)
        rust.run()

        reasons = _reasons(rust)
        assert reasons == edited | dict.fromkeys(_DEPENDENTS[corner], "dependent")
        # The engine walked the calls of the files the sync re-parsed alone.
        assert rust.held is not None
        assert _walked_go(called.of(rust.held)) == sorted(
            rel for rel in reasons if rel.endswith(cs.EXT_GO)
        )
        _assert_fresh(rust, tmp_path / "fresh")

    def test_a_longer_named_projects_package_is_not_this_ones(
        self, tmp_path: Path
    ) -> None:
        # Its module has the same path, and the name the package here moves to.
        files, edit = SYNC_CORNERS["package_renamed_to_what_its_importer_calls"]
        ((rel, text),) = edit.items()
        assert text is not None
        clause = text.split()[1]
        repo = _repo(tmp_path / "repo", files)
        rust = Synced(repo, tmp_path / "rust")
        longer = f"{_PROJECT}.zz"
        with _embedded_graph(tmp_path / "rust" / "graph.sqlite") as ingestor:
            ingestor.ensure_node_batch(cs.NodeLabel.PROJECT, {cs.KEY_NAME: longer})
            ingestor.ensure_node_batch(
                cs.NodeLabel.MODULE,
                {
                    cs.KEY_QUALIFIED_NAME: f"{longer}.queue.q",
                    cs.KEY_NAME: "q.go",
                    cs.KEY_PATH: rel,
                    cs.KEY_GO_PACKAGE: clause,
                },
            )
            ingestor.flush_all()

        _write(repo, edit)
        rust.run()

        assert _reasons(rust) == {rel: "changed", "m/m.go": "dependent"}

    # The first two are the corners of #3812's two Go sync fixes, which a run
    # with the I/O group on once needed: it walks Go's callers too.
    @pytest.mark.parametrize(
        "corner", ["interface_method_chain", "imported_result", "deleted_file"]
    )
    @pytest.mark.parametrize("how", ["sync", "reingest"])
    def test_with_the_io_group_on(
        self, how: str, corner: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(graph_updater, "default_capture", lambda: ALL_ENABLED)
        files, edit = SYNC_CORNERS[corner]
        repo = _repo(tmp_path / "repo", files)
        rust = Synced(repo, tmp_path / "rust")

        _write(repo, edit)
        if how == "sync":
            rust.run()
        else:
            rust.reingest(*_named(edit))

        _assert_fresh(rust, tmp_path / "fresh")

    @pytest.mark.parametrize("corner", sorted(SYNC_CORNERS))
    def test_with_a_string_dispatcher_declared(
        self, corner: str, tmp_path: Path, called: Calls
    ) -> None:
        # The engine reads what a string names too, in its one call pass.
        files, edit = SYNC_CORNERS[corner]
        repo = _repo(tmp_path / "repo", {**files, STRING_CALL_CONFIG: _STRING_CALLS})
        rust = Synced(repo, tmp_path / "rust")

        _write(repo, edit)
        rust.run()

        assert rust.held is not None
        assert len(called.of(rust.held)) == 1
        _assert_fresh(rust, tmp_path / "fresh")

    def test_clearing_a_go_files_state_builds_no_call_processor(
        self, tmp_path: Path
    ) -> None:
        # A sync clears a changed file's state before the definition pass,
        # and a processor built there snapshots half-built state
        # (test_callable_flow_reingest.py).
        files, _edit = SYNC_CORNERS["deleted_file"]
        repo = _repo(tmp_path / "repo", {**files, STRING_CALL_CONFIG: _STRING_CALLS})
        parsers, queries = load_parsers()
        with _embedded_graph(tmp_path / "graph.sqlite") as ingestor:
            updater = GraphUpdater(
                ingestor=ingestor,
                repo_path=repo,
                parsers=parsers,
                queries=queries,
                project_name=_PROJECT,
                skip_embeddings=True,
                state_dir=tmp_path / "state",
            )

            updater.remove_file_from_state(repo / "p" / "m.go")

            assert updater.factory._call_processor is None

    def test_the_plan_names_the_engines_siblings_as_dependents(
        self, tmp_path: Path
    ) -> None:
        files, edit = SYNC_CORNERS["method_beside_its_type"]
        repo = _repo(tmp_path / "repo", files)
        rust = Synced(repo, tmp_path / "rust")

        _write(repo, edit)
        rust.run()

        # The edited file, its package's other files, and the caller the
        # graph's edges name.
        assert _reasons(rust) == {
            "p/m.go": "changed",
            "p/i.go": "dependent",
            "p/t.go": "dependent",
            "q/q.go": "dependent",
        }

    @pytest.mark.parametrize(
        ("corner", "pair"),
        [
            # box_extra.go calls util; box.go declares the Box it hangs off.
            ("unchanged_methods_file", ("box/box_extra.go", "box/box.go")),
            # box.go calls util; box_extra.go hangs Grow on its Box.
            ("unchanged_types_file", ("box/box.go", "box/box_extra.go")),
        ],
    )
    def test_an_unchanged_go_file_brings_only_the_file_it_pairs_with(
        self, corner: str, pair: tuple[str, str], tmp_path: Path
    ) -> None:
        # The narrowed rule of issue #3781: re-parsed as util's caller, the
        # file brings the one its methods or type pair it with, not tag.go
        # or other.go, the rest of its folder.
        files, edit = SYNC_CORNERS[corner]
        repo = _repo(tmp_path / "repo", files)
        rust = Synced(repo, tmp_path / "rust")

        _write(repo, edit)
        rust.run()

        caller, paired = pair
        assert _reasons(rust) == {
            "util/util.go": "changed",
            caller: "dependent",
            paired: "dependent",
        }

    def test_a_sync_with_nothing_of_go_changed_writes_no_go_call(
        self, tmp_path: Path, called: Calls
    ) -> None:
        files, edit = SYNC_CORNERS["another_language_only"]
        repo = _repo(tmp_path / "repo", files)
        rust = Synced(repo, tmp_path / "rust")

        _write(repo, edit)
        rust.run()

        assert rust.held is not None
        (found,) = called.of(rust.held)
        assert found.files == []

    def test_with_the_type_checker(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        needs_go_type_checker()
        monkeypatch.setattr(settings, "GO_FRONTEND", cs.GoFrontend.GOTYPES)
        files, edit = SYNC_CORNERS["new_file"]
        repo = _repo(tmp_path / "repo", files)
        rust = Synced(repo, tmp_path / "rust")

        _write(repo, edit)
        rust.run()

        assert rust.held is not None
        if not rust.held.factory.definition_processor.go_call_sites:
            pytest.skip("the go/types helper could not build here")
        _assert_fresh(rust, tmp_path / "fresh")

    def test_a_callback_changed_for_an_unchanged_holder_is_a_fresh_index(
        self, tmp_path: Path
    ) -> None:
        # Go's call-site fingerprint (#3835) moves when the handed callback
        # changes, pulling Run's file back in so its edge updates from Old to
        # New and matches a fresh index (test_incremental_flow_derivations.py,
        # `test_a_go_call_site_edit_keeps_its_receivers_edges`).
        files, edit = _CALLBACK_CHANGED
        repo = _repo(tmp_path / "repo", files)
        rust = Synced(repo, tmp_path / "rust")

        _write(repo, edit)
        rust.run()

        _assert_fresh(rust, tmp_path / "fresh")


class TestAReingestIsAFreshIndex:
    @pytest.mark.parametrize("held", [False, True], ids=["fresh_updater", "watcher"])
    @pytest.mark.parametrize("corner", sorted(SYNC_CORNERS))
    def test_on_each_corner(
        self, corner: str, held: bool, tmp_path: Path, called: Calls
    ) -> None:
        files, edit = SYNC_CORNERS[corner]
        repo = _repo(tmp_path / "repo", files)
        with ExitStack() as held_open:
            rust = Synced(repo, tmp_path / "rust", held_open if held else None)
            indexed_by = rust.held
            assert indexed_by is not None
            before = len(called.of(indexed_by))

            _write(repo, edit)
            paths, deleted = _named(edit)
            rust.reingest(paths, deleted)

        # The engine's entry walked the calls of the Go files re-ingested,
        # and of none when no Go file changed.
        assert rust.held is not None
        # The watcher's updater made the fresh index's call pass too.
        since = before if rust.held is indexed_by else 0
        walked = _walked_go(called.of(rust.held)[since:])
        named = {rel for rel in paths if rel.endswith(cs.EXT_GO)}
        assert named <= set(walked)
        if not named and not deleted:
            assert walked == []
        _assert_fresh(rust, tmp_path / "fresh")

    def test_a_go_file_reruns_the_type_checker(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The engine's driver runs it, and the engine joins its facts at
        # stages 6 and 7.
        files, edit = SYNC_CORNERS["method_beside_its_type"]
        repo = _repo(tmp_path / "repo", files)
        rust = Synced(repo, tmp_path / "rust")
        ran: list[GraphUpdater] = []
        real = GraphUpdater._run_go_frontend

        def counted(self: GraphUpdater) -> None:
            ran.append(self)
            real(self)

        monkeypatch.setattr(GraphUpdater, "_run_go_frontend", counted)

        _write(repo, edit)
        rust.reingest(["p/m.go"], [])

        assert rust.held in ran


def _out_of_reach_at_stage_6(
    monkeypatch: pytest.MonkeyPatch,
    path: Path,
    back: bool = True,
    instead: str | None = None,
) -> None:
    """The next run finds `path` gone, or holding `instead`, while the engine
    reads the files of the index it folds at stage 6, ahead of pass 2
    (`_read_go_ahead`), after the run's own read hashed it, and it is back
    with its bytes once they are read, unless not `back`: then it stays gone.
    Only that run's: `--engine-mode both` applies the run again to its
    scratch graphs, which read what is there."""
    text = path.read_bytes()
    real = GraphUpdater._read_go_ahead
    taken: list[Path] = []

    def out_of_reach(
        updater: GraphUpdater,
        walked: Sequence[tuple[Path, str]],
        reparsed: Collection[str],
        committed: Mapping[str, str],
    ) -> None:
        if taken:
            real(updater, walked, reparsed, committed)
            return
        taken.append(path)
        if instead is None:
            path.unlink()
        else:
            path.write_text(instead, encoding=cs.ENCODING_UTF8)
        try:
            real(updater, walked, reparsed, committed)
        finally:
            if back:
                path.write_bytes(text)

    monkeypatch.setattr(GraphUpdater, "_read_go_ahead", out_of_reach)


class _Stopped(BaseException):
    """A stop no per-file handler takes, as Ctrl+C's KeyboardInterrupt."""


def _observe(
    ingestor: IngestorProtocol,
    repo: Path,
    caller: str,
    callee: str,
    callee_label: cs.NodeLabel = cs.NodeLabel.FUNCTION,
) -> None:
    """A trace's observation that the function `caller` calls `callee` (each
    under the project), which no static pass sees, written as `cgr trace`
    ingests one."""
    assert isinstance(ingestor, MemgraphIngestor)
    write_trace_edge(
        ingestor,
        ResolvedFrame(cs.NodeLabel.FUNCTION, f"{_PROJECT}.{caller}"),
        ResolvedFrame(callee_label, f"{_PROJECT}.{callee}"),
        {
            cs.TRACE_PROP_DYNAMIC: True,
            cs.TRACE_PROP_CALL_COUNT: 2,
            cs.TRACE_PROP_STALE: False,
        },
        True,
        repo,
        None,
    )
    ingestor.flush_all()


# `p.M`, the target of `q.R`'s observed call; the edit a run re-parses it
# for; and a version without it that the engine reads ahead in its place.
_M_FILE = "p/m.go"
_M_SOURCE = "package p\n\nfunc M() int { return 1 }\n"
_M_EDITED = "package p\n\n// edited\nfunc M() int { return 1 }\n"
_M_REPLACED = "package p\n\nfunc Other() int { return 1 }\n"


# A Go file in a folder an `__init__.py` turns into a Python package, its
# Module, and a version the engine reads ahead in its place.
_SERVER_FILE = "p/server.go"
_SERVER_MODULE = f"{_PROJECT}.p.server"
_SERVER_SOURCE = "package p\n\nfunc Serve() {}\n"
_SERVER_REPLACED = "package p\n\nfunc Other() {}\n"
_INIT_FILE = "p/__init__.py"


def _containers_of(graph: list[str], module_qn: str) -> list[tuple[str, str]]:
    """The label and key of each node in `graph` that holds the Module
    `module_qn`."""
    return [
        (fields[2], fields[3])
        for fields in (line.split("\t") for line in graph)
        if fields[:2] == ["E", "CONTAINS_MODULE"] and fields[5] == f'"{module_qn}"'
    ]


def _observed_r_calls_m(graph: list[str]) -> list[str]:
    """The trace's observed `q.R -> p.M` call (`_observe`) in `graph`."""
    observed = (f'"{_PROJECT}.q.q.R"', f'"{_PROJECT}.p.m.M"')
    return [
        line
        for line in graph
        if line.startswith("E\tCALLS\t")
        and (line.split("\t")[3], line.split("\t")[5]) == observed
        and '"dynamic":true' in line
    ]


# `cmd.Main -> app.Client -> svc.Service`, a package each.
_SERVICE_CHAIN = {
    "svc/service.go": "package svc\n\nfunc Service() int { return 1 }\n",
    "app/client.go": (
        'package app\n\nimport "example.com/m/svc"\n\n'
        "func Client() int { return svc.Service() }\n"
    ),
    "cmd/main.go": (
        'package cmd\n\nimport "example.com/m/app"\n\n'
        "func Main() int { return app.Client() }\n"
    ),
}


def _static_calls(graph: list[str]) -> set[tuple[str, str]]:
    """The caller and callee of each CALLS edge in `graph` a static pass
    wrote."""
    return {
        (fields[3], fields[5])
        for fields in (line.split("\t") for line in graph)
        if fields[:2] == ["E", "CALLS"] and '"dynamic":true' not in fields[6]
    }


def _run_hands(graph: list[str]) -> list[str]:
    """The functions, under the project, `it.Run`'s flow edges in `graph`
    reach: those it is handed (`_CALLBACK_CHANGED`)."""
    run = f'"{_PROJECT}.it.it.Run"'
    return sorted(
        fields[5].strip('"').removeprefix(f"{_PROJECT}.")
        for fields in (line.split("\t") for line in graph)
        if fields[:2] == ["E", "CALLS"] and fields[3] == run
    )


def _hash_cache(state: Path) -> dict[str, str]:
    return json.loads(
        (state / cs.HASH_CACHE_FILENAME).read_text(encoding=cs.ENCODING_UTF8)
    )


class TestAFileOutOfReachAfterItsParse:
    """A Go file a sync or a re-ingest hashed, out of reach when the engine
    reads it, for the index (ahead of pass 2) or for its calls at stage 7.
    Read ahead, the run leaves it alone, as the hash pass leaves a file it
    cannot read: it keeps what the graph held, and the calls into it from
    the files the run re-parsed beside it (`q/q.go` calls its `N`) are
    missing, the index holding none of it. At stage 7 its own calls are
    missing. The hash cache the run publishes marks them, and the next sync
    reads them again and leaves what a fresh index does (PR #3959 review).
    A re-ingest publishes its cache apart from a run's."""

    @pytest.mark.parametrize("stage", [6, 7])
    @pytest.mark.parametrize("how", ["sync", "reingest", "watcher"])
    def test_is_marked_for_the_next_sync(
        self, how: str, stage: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        files, edit = SYNC_CORNERS["method_beside_its_type"]
        repo = _repo(tmp_path / "repo", files)
        with ExitStack() as held_open:
            rust = Synced(
                repo,
                tmp_path / "rust",
                held_open if how == "watcher" else None,
            )
            _write(repo, edit)
            if stage == 6:
                _out_of_reach_at_stage_6(monkeypatch, repo / "p" / "m.go")
            else:
                _out_of_reach_at_stage_7(
                    monkeypatch, repo / "p" / "m.go", as_folder=False, back=True
                )
            if how == "sync":
                rust.run()
            else:
                rust.reingest(["p/m.go"], [])
            hashes = json.loads(
                (tmp_path / "rust" / "state" / cs.HASH_CACHE_FILENAME).read_text(
                    encoding=cs.ENCODING_UTF8
                )
            )
            assert hashes["p/m.go"] == cs.HASH_CACHE_UNREADABLE
            if stage == 6:
                assert hashes["q/q.go"] == cs.HASH_CACHE_UNREADABLE

            rust.run()

        _assert_fresh(rust, tmp_path / "fresh")

    def test_a_reingest_does_not_report_it_re_parsed(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Out of reach when the engine read it ahead, `p/m.go` is back when
        # the re-ingest reads it, but no rows wrote its definitions back: the
        # report leaves it out, as it does a file it could not read, and the
        # hash cache marks it for the next sync. So it does `q/q.go`, which
        # imports p and is left alone with it. `z/z.go`, which imports
        # nothing of p and whose rows the engine wrote, is reported
        # re-parsed though it is marked too.
        files, edit = SYNC_CORNERS["method_beside_its_type"]
        repo = _repo(tmp_path / "repo", files)
        rust = Synced(repo, tmp_path / "rust")
        _write(repo, edit)
        _out_of_reach_at_stage_6(monkeypatch, repo / "p" / "m.go")

        report = rust.reingest(["p/m.go", "q/q.go", "z/z.go"], [])

        assert "p/m.go" not in report.reparsed
        assert "q/q.go" not in report.reparsed
        assert "z/z.go" in report.reparsed
        hashes = json.loads(
            (tmp_path / "rust" / "state" / cs.HASH_CACHE_FILENAME).read_text(
                encoding=cs.ENCODING_UTF8
            )
        )
        assert hashes["p/m.go"] == cs.HASH_CACHE_UNREADABLE
        assert hashes["q/q.go"] == cs.HASH_CACHE_UNREADABLE

    @pytest.mark.parametrize("how", ["sync", "reingest"])
    def test_a_caller_in_another_package_keeps_its_edge_into_a_package_left_alone(
        self, how: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The run edits svc and app, which calls `svc.Service`, and cmd,
        # which calls `app.Client`. Out of reach when the engine reads it
        # ahead, svc is left alone, and the index holds nothing of it: app,
        # re-parsed, would lose its edge into `Service`, which the graph
        # still holds, and cmd its edge into `Client` once app is left alone
        # too. Each package importing one left alone is left alone with it,
        # its edges kept, and the next sync leaves what a fresh index does.
        repo = _repo(tmp_path / "repo", _SERVICE_CHAIN)
        rust = Synced(repo, tmp_path / "rust")
        kept = {
            (f'"{_PROJECT}.app.client.Client"', f'"{_PROJECT}.svc.service.Service"'),
            (f'"{_PROJECT}.cmd.main.Main"', f'"{_PROJECT}.app.client.Client"'),
        }
        assert kept <= _static_calls(rust.graph)
        _write(
            repo,
            {
                path: text.replace("\nfunc ", "\n// edited\nfunc ", 1)
                for path, text in _SERVICE_CHAIN.items()
            },
        )
        _out_of_reach_at_stage_6(monkeypatch, repo / "svc" / "service.go")

        if how == "sync":
            rust.run()
        else:
            rust.reingest(sorted(_SERVICE_CHAIN), [])

        assert kept <= _static_calls(rust.graph)
        hashes = _hash_cache(tmp_path / "rust" / "state")
        assert {path: hashes[path] for path in _SERVICE_CHAIN} == dict.fromkeys(
            _SERVICE_CHAIN, cs.HASH_CACHE_UNREADABLE
        )

        rust.run()

        assert kept <= _static_calls(rust.graph)
        _assert_fresh(rust, tmp_path / "fresh")

    def test_the_watcher_re_ingests_what_a_re_ingest_deferred(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The watcher's re-ingest of `p/m.go` finds it out of reach when the
        # engine reads it ahead: it leaves p, and q, which imports it, as the
        # graph held them, and reports them deferred. The watcher queues each
        # again; the read alike by then, the first retry applies the edit and
        # the rest are dropped, and the graph is a fresh index's.
        files, edit = SYNC_CORNERS["method_beside_its_type"]
        repo = _repo(tmp_path / "repo", files)
        ManualTimer.reset()
        with ExitStack() as held_open:
            rust = Synced(repo, tmp_path / "rust", held_open)
            assert rust.held is not None
            handler = CodeChangeEventHandler(
                rust.held, debounce_seconds=0, timer_factory=ManualTimer
            )
            _write(repo, edit)
            _out_of_reach_at_stage_6(monkeypatch, repo / "p" / "m.go")

            handler.dispatch(FileModifiedEvent(str(repo / "p" / "m.go")))

            assert sorted(retry.args[0] for retry in ManualTimer.pending) == [
                str(Path(key)) for key in ("p/i.go", "p/m.go", "p/t.go", "q/q.go")
            ]
            assert ManualTimer.fire_all() == 1
            assert ManualTimer.pending == []
            graph = _stored(rust.held.ingestor, repo)
        ManualTimer.reset()

        fresh = Synced(repo, tmp_path / "fresh")
        _assert_same(fresh.graph, graph, "graph against a fresh index")

    def test_the_imports_that_leave_a_package_alone_are_read_in_every_form(
        self,
    ) -> None:
        # A single import, a parenthesised list, an alias, a dot import, a
        # blank one and a raw string all name the package they import.
        parsers, _queries = load_parsers()
        if L.GO not in parsers:
            pytest.skip("go parser not available")
        source = (
            'package q\n\nimport "example.com/m/a"\n\nimport (\n'
            '\t"fmt"\n\tb "example.com/m/b"\n\t. "example.com/m/c"\n'
            '\t_ "example.com/m/d"\n\t`example.com/m/e`\n)\n\nfunc Q() {}\n'
        )
        root = parsers[L.GO].parse(source.encode()).root_node

        assert go_sources.import_paths(root) == [
            "example.com/m/a",
            "fmt",
            "example.com/m/b",
            "example.com/m/c",
            "example.com/m/d",
            "example.com/m/e",
        ]

    def test_a_reingest_of_a_go_file_the_walk_cannot_list_writes_it(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # A re-ingest takes a file by the path it is named by, which a folder
        # the walk cannot list hides from the walk. The engine reads and
        # claims it all the same, at its place in the walk's order, so its
        # rows are written, and the graph is a fresh index's.
        files, edit = SYNC_CORNERS["method_beside_its_type"]
        repo = _repo(tmp_path / "repo", files)
        rust = Synced(repo, tmp_path / "rust")
        _write(repo, edit)
        own_state = tmp_path / "rust" / "state"
        real = GraphUpdater._walked_files

        def unlisted(updater: GraphUpdater) -> list[tuple[Path, str]]:
            walked = real(updater)
            if updater._state_dir != own_state:
                return walked
            return [(path, key) for path, key in walked if key != "p/m.go"]

        with monkeypatch.context() as hidden:
            hidden.setattr(GraphUpdater, "_walked_files", unlisted)
            report = rust.reingest(["p/m.go"], [])

        assert "p/m.go" in report.reparsed
        _assert_fresh(rust, tmp_path / "fresh")

    def test_an_unchanged_caller_of_a_file_left_alone_keeps_its_edge(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # `q.Q` calls `box.F`, which calls `util.Log`. Without IMPORTS and
        # REFERENCES, editing util re-parses box beside it but not q. Out of
        # reach when the engine reads it ahead, box is left alone: its
        # subtree stays, and with it q's edge into `F`, which no later sync
        # would find q to rebuild, and box's own edge into `Log`, captured
        # and restored as an unchanged caller's. The run marks box and what
        # it re-parsed, and the next sync leaves what a fresh index does.
        default = graph_updater.default_capture()
        without = default.enabled_rels - {
            cs.RelationshipType.IMPORTS,
            cs.RelationshipType.REFERENCES,
        }
        monkeypatch.setattr(
            graph_updater,
            "default_capture",
            lambda: CaptureSelection(
                enabled_rels=without,
                enabled_node_labels=default.enabled_node_labels,
            ),
        )
        repo = _repo(tmp_path / "repo", _CALLER_CHAIN)
        rust = Synced(repo, tmp_path / "rust")
        _write(repo, _LOG_EDITED)
        _out_of_reach_at_stage_6(monkeypatch, repo / "box" / "box.go")

        rust.run()

        assert set(_reasons(rust)) == {"util/util.go"}
        calls = {
            (line.split("\t")[3], line.split("\t")[5])
            for line in rust.graph
            if line.startswith("E\tCALLS\t")
        }
        assert (f'"{_PROJECT}.q.q.Q"', f'"{_PROJECT}.box.box.F"') in calls
        assert (f'"{_PROJECT}.box.box.F"', f'"{_PROJECT}.util.util.Log"') in calls
        hashes = json.loads(
            (tmp_path / "rust" / "state" / cs.HASH_CACHE_FILENAME).read_text(
                encoding=cs.ENCODING_UTF8
            )
        )
        assert hashes["box/box.go"] == cs.HASH_CACHE_UNREADABLE
        assert hashes["util/util.go"] == cs.HASH_CACHE_UNREADABLE

        rust.run()

        _assert_fresh(rust, tmp_path / "fresh")

    @pytest.mark.parametrize("back", ["at_once", "after_the_run", "never"])
    @pytest.mark.parametrize("how", ["sync", "reingest"])
    def test_a_file_left_alone_keeps_the_runtime_observations_on_it(
        self, how: str, back: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # A trace saw `q.R` call `p.M`, which no static pass sees. `p/m.go`
        # changes and is out of reach when the engine reads it ahead: left
        # alone, it keeps `M` and the observation on it, which only the
        # graph holds and which a deleted `M` would have taken for good,
        # whether it is back at once or after the run, when the sync's prune
        # would have read it as gone. The next sync re-parses it and carries
        # the observation over, or, if it never comes back, deletes it.
        edited = "package p\n\n// edited\nfunc M() int { return 1 }\n"
        repo = _repo(
            tmp_path / "repo",
            {
                "p/m.go": "package p\n\nfunc M() int { return 1 }\n",
                "q/q.go": (
                    'package q\n\nimport "example.com/m/p"\n\n'
                    "func Q() int { return p.M() }\n\nfunc R() {}\n"
                ),
            },
        )
        path = repo / "p" / "m.go"
        observed = (f'"{_PROJECT}.q.q.R"', f'"{_PROJECT}.p.m.M"')

        def observations(graph: list[str]) -> list[str]:
            return [
                line
                for line in graph
                if line.startswith("E\tCALLS\t")
                and (line.split("\t")[3], line.split("\t")[5]) == observed
                and '"dynamic":true' in line
            ]

        def hashes() -> dict[str, str]:
            return json.loads(
                (tmp_path / "rust" / "state" / cs.HASH_CACHE_FILENAME).read_text(
                    encoding=cs.ENCODING_UTF8
                )
            )

        with ExitStack() as held_open:
            rust = Synced(repo, tmp_path / "rust", held_open)
            assert rust.held is not None
            _observe(rust.held.ingestor, repo, "q.q.R", "p.m.M")
            _write(repo, {"p/m.go": edited})
            _out_of_reach_at_stage_6(monkeypatch, path, back=back == "at_once")

            if how == "sync":
                rust.run()
            else:
                rust.reingest(["p/m.go"], [])

            assert any(f'"{_PROJECT}.p.m.M"' in line for line in rust.graph)
            assert len(observations(rust.graph)) == 1
            assert hashes()["p/m.go"] == cs.HASH_CACHE_UNREADABLE

            if back == "after_the_run":
                path.write_text(edited, encoding=cs.ENCODING_UTF8)
            rust.run()

        fresh = Synced(repo, tmp_path / "fresh")
        if back == "never":
            assert "p/m.go" not in hashes()
            assert not any(f'"{_PROJECT}.p.m.M"' in line for line in rust.graph)
            _assert_same(fresh.graph, rust.graph, "graph")
            return
        assert hashes()["p/m.go"] != cs.HASH_CACHE_UNREADABLE
        carried = observations(rust.graph)
        assert len(carried) == 1
        _assert_same(
            fresh.graph, [line for line in rust.graph if line not in carried], "graph"
        )

    @pytest.mark.parametrize("case", ["read_without_it", "method_beside_its_type"])
    def test_a_package_read_apart_keeps_what_the_graph_held(
        self, case: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # A trace saw `q.R` call `M`, which no static pass sees, and the sync
        # re-parses `M`'s package. Either the engine reads `p/m.go` ahead as
        # a version without `M`, put back after (`read_without_it`), or it
        # cannot read it, which declares `M` on the type `T` of `p/t.go`,
        # changed too (`method_beside_its_type`): replacing `p/t.go` alone
        # would delete `M` with `T`'s DEFINES_METHOD. Either way the sync
        # leaves the package alone, with `M` and the observation on it, and
        # the next sync re-parses it and carries the observation over.
        if case == "read_without_it":
            files = {"p/m.go": "package p\n\nfunc M() int { return 1 }\n"}
            edits = {"p/m.go": "package p\n\n// edited\nfunc M() int { return 1 }\n"}
            instead: str | None = "package p\n\nfunc Other() int { return 1 }\n"
            label, callee = cs.NodeLabel.FUNCTION, "p.m.M"
        else:
            files = {
                "p/t.go": "package p\n\ntype T struct{}\n",
                "p/m.go": "package p\n\nfunc (T) M() int { return 1 }\n",
            }
            edits = {
                "p/t.go": "package p\n\n// edited\ntype T struct{}\n",
                "p/m.go": "package p\n\n// edited\nfunc (T) M() int { return 1 }\n",
            }
            instead = None
            label, callee = cs.NodeLabel.METHOD, "p.t.T.M"
        repo = _repo(
            tmp_path / "repo",
            {**files, "q/q.go": "package q\n\nfunc R() {}\n"},
        )
        observed = (f'"{_PROJECT}.q.q.R"', f'"{_PROJECT}.{callee}"')

        def observations(graph: list[str]) -> list[str]:
            return [
                line
                for line in graph
                if line.startswith("E\tCALLS\t")
                and (line.split("\t")[3], line.split("\t")[5]) == observed
                and '"dynamic":true' in line
            ]

        with ExitStack() as held_open:
            rust = Synced(repo, tmp_path / "rust", held_open)
            assert rust.held is not None
            assert any(f'"{_PROJECT}.{callee}"' in line for line in rust.graph)
            _observe(rust.held.ingestor, repo, "q.q.R", callee, label)
            _write(repo, edits)
            _out_of_reach_at_stage_6(monkeypatch, repo / "p" / "m.go", instead=instead)

            rust.run()

            assert any(f'"{_PROJECT}.{callee}"' in line for line in rust.graph)
            assert len(observations(rust.graph)) == 1
            hashes = json.loads(
                (tmp_path / "rust" / "state" / cs.HASH_CACHE_FILENAME).read_text(
                    encoding=cs.ENCODING_UTF8
                )
            )
            assert {key: hashes[key] for key in files} == dict.fromkeys(
                files, cs.HASH_CACHE_UNREADABLE
            )

            rust.run()

        carried = observations(rust.graph)
        assert len(carried) == 1
        fresh = Synced(repo, tmp_path / "fresh")
        _assert_same(
            fresh.graph, [line for line in rust.graph if line not in carried], "graph"
        )

    def test_a_full_scan_into_a_graph_that_holds_the_package_keeps_it(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # A trace saw `q.R` call `p.M`. With the hash cache gone, a sync
        # scans every file afresh, but into a graph that still holds `M` and
        # the observation. The engine reads `p/m.go` ahead as a version
        # without `M`, put back after: a first build would write that read,
        # this sync would delete `M` and the observation with it for good, so
        # it leaves the package alone as a sync with its cache does, and the
        # next sync re-parses it and carries the observation over.
        repo = _repo(
            tmp_path / "repo",
            {_M_FILE: _M_SOURCE, "q/q.go": "package q\n\nfunc R() {}\n"},
        )
        state = tmp_path / "rust" / "state"
        rust = Synced(repo, tmp_path / "rust")
        with _embedded_graph(tmp_path / "rust" / "graph.sqlite") as ingestor:
            _observe(ingestor, repo, "q.q.R", "p.m.M")
        _write(repo, {_M_FILE: _M_EDITED})
        (state / cs.HASH_CACHE_FILENAME).unlink()
        _out_of_reach_at_stage_6(monkeypatch, repo / _M_FILE, instead=_M_REPLACED)

        rust.run()

        assert any(f'"{_PROJECT}.p.m.M"' in line for line in rust.graph)
        assert len(_observed_r_calls_m(rust.graph)) == 1
        assert _hash_cache(state)[_M_FILE] == cs.HASH_CACHE_UNREADABLE

        rust.run()

        carried = _observed_r_calls_m(rust.graph)
        assert len(carried) == 1
        fresh = Synced(repo, tmp_path / "fresh")
        _assert_same(
            fresh.graph, [line for line in rust.graph if line not in carried], "graph"
        )

    def test_a_reingest_that_read_another_version_ahead_keeps_the_observations(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # A trace saw `q.R` call `p.M`. While the engine reads `p/m.go` ahead
        # of a re-ingest, `Other` stands in `M`'s place, and `M` is back
        # before the re-ingest reads the file itself. A re-ingest has no
        # change scan to hold the engine's read against, so it holds it
        # against the bytes its re-parse takes: they differ, so it leaves
        # the package alone, with `M` and the observation on it, which a
        # write of the engine's read would have dropped for good. The next
        # sync re-parses it and carries the observation over.
        repo = _repo(
            tmp_path / "repo",
            {
                _M_FILE: _M_SOURCE,
                "q/q.go": (
                    'package q\n\nimport "example.com/m/p"\n\n'
                    "func Q() int { return p.M() }\n\nfunc R() {}\n"
                ),
            },
        )
        state = tmp_path / "rust" / "state"
        with ExitStack() as held_open:
            rust = Synced(repo, tmp_path / "rust", held_open)
            assert rust.held is not None
            _observe(rust.held.ingestor, repo, "q.q.R", "p.m.M")
            _write(repo, {_M_FILE: _M_EDITED})
            _out_of_reach_at_stage_6(monkeypatch, repo / _M_FILE, instead=_M_REPLACED)

            report = rust.reingest([_M_FILE], [])

            assert any(f'"{_PROJECT}.p.m.M"' in line for line in rust.graph)
            assert len(_observed_r_calls_m(rust.graph)) == 1
            assert _hash_cache(state)[_M_FILE] == cs.HASH_CACHE_UNREADABLE
            assert _M_FILE not in report.reparsed

            rust.run()

        carried = _observed_r_calls_m(rust.graph)
        assert len(carried) == 1
        fresh = Synced(repo, tmp_path / "fresh")
        _assert_same(
            fresh.graph, [line for line in rust.graph if line not in carried], "graph"
        )

    @pytest.mark.parametrize("how", ["sync", "reingest"])
    def test_a_callback_saved_as_the_engine_reads_ahead_moves_on_the_retry(
        self, how: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The run plans from a comment added to c.go, which moves no code, so
        # Run's file stays out of its re-parse (`go_call_sites`). The version
        # handing Run `h.New` is saved before the engine reads c.go ahead, and
        # stays. Had the run written that read, Main would hold its new
        # anchor and its edge to `h.New`, Run its edge to `h.Old`, and the
        # retry would find no code of Main's moved to bring Run's file in.
        # The read is apart from the bytes the plan was made from, so the run
        # leaves c's package alone and writes nothing of it; the retry reads
        # the save against what the graph kept, re-parses Run's file with
        # c.go, and trades `Run -> Old` for the `Run -> New` a fresh index
        # writes (CodeRabbit on PR #3986).
        files, edit = _CALLBACK_CHANGED
        caller = "c/c.go"
        commented = _CALLER_OF_RUN.replace(
            "func Main", "// Main runs h.Old.\nfunc Main"
        )
        repo = _repo(tmp_path / "repo", files)
        state = tmp_path / "rust" / "state"
        rust = Synced(repo, tmp_path / "rust")
        indexed = rust.graph
        assert _run_hands(indexed) == ["h.h.Old"]
        _write(repo, {caller: commented})
        _out_of_reach_at_stage_6(
            monkeypatch, repo / caller, back=False, instead=edit[caller]
        )

        if how == "sync":
            rust.run()
        else:
            rust.reingest([caller], [])

        _assert_same(indexed, rust.graph, "graph after the run left c alone")
        assert _hash_cache(state)[caller] == cs.HASH_CACHE_UNREADABLE

        rust.run()

        assert _run_hands(rust.graph) == ["h.h.New"]
        assert _hash_cache(state)[caller] != cs.HASH_CACHE_UNREADABLE
        _assert_fresh(rust, tmp_path / "fresh")

    def test_a_caller_whose_edge_meets_a_target_of_another_kind_is_read_again(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # q/q.go's `Use` takes a `p.Helper`, an ACCEPTS edge that makes it no
        # dependent of p/p.go with IMPORTS off, so the sync leaves it unparsed
        # and captures the edge. The sync turns `Helper` into an interface,
        # under the same name, on a run whose index lacks z/z.go, out of
        # reach ahead of pass 2: the restore rejects the edge, its target
        # back as another kind, so the run marks the caller as it marks the
        # caller of an edge whose target is gone, and the next sync leaves
        # what a fresh index does.
        without = graph_updater.default_capture().enabled_rels - {
            cs.RelationshipType.IMPORTS
        }
        default = graph_updater.default_capture()
        monkeypatch.setattr(
            graph_updater,
            "default_capture",
            lambda: CaptureSelection(
                enabled_rels=without,
                enabled_node_labels=default.enabled_node_labels,
            ),
        )
        repo = _repo(
            tmp_path / "repo",
            {
                "p/p.go": "package p\n\ntype Helper struct{}\n",
                "q/q.go": (
                    'package q\n\nimport "example.com/m/p"\n\nfunc Use(h p.Helper) {}\n'
                ),
                "z/z.go": "package z\n\nfunc Z() {}\n",
            },
        )
        rust = Synced(repo, tmp_path / "rust")
        assert any(
            "ACCEPTS" in line and f'"{_PROJECT}.p.p.Helper"' in line
            for line in rust.graph
        )
        _write(
            repo,
            {
                "p/p.go": "package p\n\ntype Helper interface{}\n",
                "z/z.go": "package z\n\n// edited\nfunc Z() {}\n",
            },
        )
        _out_of_reach_at_stage_6(monkeypatch, repo / "z" / "z.go")

        rust.run()

        hashes = json.loads(
            (tmp_path / "rust" / "state" / cs.HASH_CACHE_FILENAME).read_text(
                encoding=cs.ENCODING_UTF8
            )
        )
        assert hashes["q/q.go"] == cs.HASH_CACHE_UNREADABLE

        rust.run()

        _assert_fresh(rust, tmp_path / "fresh")

    def test_a_route_file_read_apart_at_the_route_scan_keeps_its_endpoints(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The route scan reads app/app.go from disk after the engine read it:
        # edited in between to serve `/other`, put back after, its bytes are
        # not those the index was read from, so the scan writes no endpoint
        # of them and marks the file, and the next sync writes what a fresh
        # index does.
        server = (
            'package app\n\nimport "net/http"\n\n'
            "func handle(w http.ResponseWriter, r *http.Request) {}\n\n"
            'func Serve() {\n\thttp.HandleFunc("/inventory", handle)\n}\n'
        )
        monkeypatch.setattr(graph_updater, "default_capture", lambda: ALL_ENABLED)
        repo = _repo(tmp_path / "repo", {"app/app.go": server})
        path = repo / "app" / "app.go"
        own_state = tmp_path / "rust" / "state"
        real = GraphUpdater._emit_route_call_endpoints

        def edited_meanwhile(
            updater: GraphUpdater, only: set[str] | None = None
        ) -> None:
            if updater._state_dir != own_state:
                real(updater, only)
                return
            text = path.read_text(encoding=cs.ENCODING_UTF8)
            path.write_text(
                text.replace("/inventory", "/other"), encoding=cs.ENCODING_UTF8
            )
            try:
                real(updater, only)
            finally:
                path.write_text(text, encoding=cs.ENCODING_UTF8)

        with ExitStack() as held_open:
            rust = Synced(repo, tmp_path / "rust", held_open)
            assert any("/inventory" in line for line in rust.graph)
            _write(
                repo, {"app/app.go": server.replace("func Serve", "// s\nfunc Serve")}
            )
            with monkeypatch.context() as racing:
                racing.setattr(
                    GraphUpdater, "_emit_route_call_endpoints", edited_meanwhile
                )
                rust.run()

            assert any(
                "/inventory" in line and "\tEXPOSES\t" in line for line in rust.graph
            )
            assert not any("/other" in line for line in rust.graph)
            hashes = json.loads(
                (own_state / cs.HASH_CACHE_FILENAME).read_text(
                    encoding=cs.ENCODING_UTF8
                )
            )
            assert hashes["app/app.go"] == cs.HASH_CACHE_UNREADABLE

            rust.run()

        _assert_fresh(rust, tmp_path / "fresh")

    @pytest.mark.parametrize("init", ["added", "deleted"])
    @pytest.mark.parametrize("how", ["sync", "reingest"])
    def test_a_package_flip_keeps_the_container_of_a_file_left_alone(
        self, how: str, init: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # An `__init__.py` added beside `p/server.go` turns the Folder `p`
        # into a Package, or deleted turns the Package into a Folder, and the
        # run re-parses `server.go` to hang it off the new node. The engine
        # reads it ahead as other bytes, so the run leaves it alone with its
        # Module on the old node, which the run keeps rather than leave the
        # Module with no container. The next sync re-parses it under the new
        # node and drops the old one, as a fresh index has it.
        old = {
            "added": ("Folder", '"<root>/p"'),
            "deleted": ("Package", f'"{_PROJECT}.p"'),
        }[init]
        files = {_SERVER_FILE: _SERVER_SOURCE}
        if init == "deleted":
            files[_INIT_FILE] = ""
        repo = _repo(tmp_path / "repo", files)
        state = tmp_path / "rust" / "state"
        rust = Synced(repo, tmp_path / "rust")
        assert _containers_of(rust.graph, _SERVER_MODULE) == [old]
        _write(repo, {_INIT_FILE: "" if init == "added" else None})
        _out_of_reach_at_stage_6(
            monkeypatch, repo / _SERVER_FILE, instead=_SERVER_REPLACED
        )

        if how == "sync":
            rust.run()
        elif init == "added":
            rust.reingest([_INIT_FILE], [])
        else:
            rust.reingest([], [_INIT_FILE])

        assert _containers_of(rust.graph, _SERVER_MODULE) == [old]
        assert _hash_cache(state)[_SERVER_FILE] == cs.HASH_CACHE_UNREADABLE

        rust.run()

        _assert_fresh(rust, tmp_path / "fresh")


class TestARaisingReingest:
    """A re-ingest a store write stops after it deleted the old subtrees: it
    still puts back what only the graph held, then raises."""

    def test_a_reingest_whose_go_rows_raise_keeps_the_runtime_observations(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The store refuses Go's rows as a re-ingest writes them, at stage 6
        # and again on its way out. The observation on `M`, whose old node
        # the re-ingest deleted, is carried over all the same once the rows
        # were tried, and the error is raised after it.
        repo = _repo(
            tmp_path / "repo",
            {
                "p/m.go": "package p\n\nfunc M() int { return 1 }\n",
                "q/q.go": (
                    'package q\n\nimport "example.com/m/p"\n\n'
                    "func Q() int { return p.M() }\n\nfunc R() {}\n"
                ),
            },
        )
        real = go_engine.write_definition_rows

        def refused(*args: object, **kwargs: object) -> frozenset[tuple[str, str]]:
            real(*args, **kwargs)
            raise RuntimeError("store refused")

        with ExitStack() as held_open:
            rust = Synced(repo, tmp_path / "rust", held_open)
            assert rust.held is not None
            ingestor = rust.held.ingestor
            _observe(ingestor, repo, "q.q.R", "p.m.M")
            _write(
                repo, {"p/m.go": "package p\n\n// edited\nfunc M() int { return 1 }\n"}
            )

            with monkeypatch.context() as patch:
                patch.setattr(go_engine, "write_definition_rows", refused)
                with pytest.raises(RuntimeError, match="store refused"):
                    rust.reingest(["p/m.go"], [])

            assert isinstance(ingestor, MemgraphIngestor)
            ingestor.flush_all()
            graph = canonical(
                json.loads(json.dumps(ingestor.export_graph_to_dict())), repo
            )
        assert any(
            line.startswith("E\tCALLS\t")
            and f'"{_PROJECT}.q.q.R"' in line
            and f'"{_PROJECT}.p.m.M"' in line
            and '"dynamic":true' in line
            for line in graph
        )


def _stopped_once_registered(
    stopping: pytest.MonkeyPatch, own_state: Path, rel_path: str
) -> list[str]:
    """Stop the run whose state is `own_state`, as by Ctrl+C, which no
    per-file handler takes, once the place of `rel_path` in pass 2 has
    registered its definitions, before the place returns; the list names the
    file once it has. Only that run's: `--engine-mode both` applies the run
    again to its scratch graphs."""
    real_slot = GraphUpdater._register_go_slot
    real_register = go_engine.register_slot
    ours: list[bool] = []
    stopped: list[str] = []

    def own_slot(
        updater: GraphUpdater, filepath: Path, key: str | None, digest: str | None
    ) -> bool:
        ours[:] = [updater._state_dir == own_state]
        try:
            return real_slot(updater, filepath, key, digest)
        finally:
            ours[:] = []

    def stopped_once(
        module_qn: str,
        registered: str,
        definitions: Sequence[go_engine.GoSlotDefinition],
        into: go_engine.GoSlotRegistries,
    ) -> None:
        real_register(module_qn, registered, definitions, into)
        if any(ours) and registered == rel_path and not stopped:
            stopped.append(registered)
            raise _Stopped

    stopping.setattr(GraphUpdater, "_register_go_slot", own_slot)
    stopping.setattr(go_engine, "register_slot", stopped_once)
    return stopped


def _stored(ingestor: IngestorProtocol, repo: Path) -> list[str]:
    """What `ingestor` holds once its queue is flushed, as lines."""
    assert isinstance(ingestor, MemgraphIngestor)
    ingestor.flush_all()
    return canonical(json.loads(json.dumps(ingestor.export_graph_to_dict())), repo)


def _holds_m(graph: list[str]) -> bool:
    return any(
        line.startswith(f"N\t{cs.NodeLabel.FUNCTION}\t")
        and f'"{_PROJECT}.p.m.M"' in line
        for line in graph
    )


class TestAStopAsAGoFileRegisters:
    """A run or a re-ingest stopped once a Go file's place in pass 2 has
    registered its definitions, before the place returns: the file was due
    for its rows before anything of it was registered, so it is written on
    the way out (#3988 review)."""

    def test_a_sync_writes_its_rows(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        repo = _repo(tmp_path / "repo", {_M_FILE: _M_SOURCE})
        with ExitStack() as held_open:
            rust = Synced(repo, tmp_path / "rust", held_open)
            assert rust.held is not None
            ingestor = rust.held.ingestor
            _write(repo, {_M_FILE: _M_EDITED})

            with monkeypatch.context() as stopping:
                stopped = _stopped_once_registered(
                    stopping, tmp_path / "rust" / "state", _M_FILE
                )
                with pytest.raises(_Stopped):
                    rust.run()

            assert stopped == [_M_FILE]
            assert _holds_m(_stored(ingestor, repo))

            rust.run()

        _assert_fresh(rust, tmp_path / "fresh")

    def test_a_reingest_writes_its_rows_and_carries_the_runtime_observations(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # A trace saw `a.R` call `p.M`, which no static pass sees, so the
        # re-ingest of `p/m.go` re-parses `a/a.go`, its caller, too, which
        # registers first. Written on the way out, `M` is there for the
        # observation, which lives in the graph alone and went with `M`'s
        # old node, to be carried over.
        repo = _repo(
            tmp_path / "repo",
            {_M_FILE: _M_SOURCE, "a/a.go": "package a\n\nfunc R() {}\n"},
        )
        observed = (f'"{_PROJECT}.a.a.R"', f'"{_PROJECT}.p.m.M"')

        def observations(graph: list[str]) -> list[str]:
            return [
                line
                for line in graph
                if line.startswith("E\tCALLS\t")
                and (line.split("\t")[3], line.split("\t")[5]) == observed
                and '"dynamic":true' in line
            ]

        with ExitStack() as held_open:
            rust = Synced(repo, tmp_path / "rust", held_open)
            assert rust.held is not None
            ingestor = rust.held.ingestor
            _observe(ingestor, repo, "a.a.R", "p.m.M")
            _write(repo, {_M_FILE: _M_EDITED})

            with monkeypatch.context() as stopping:
                stopped = _stopped_once_registered(
                    stopping, tmp_path / "rust" / "state", _M_FILE
                )
                with pytest.raises(_Stopped):
                    rust.reingest([_M_FILE], [])

            assert stopped == [_M_FILE]
            graph = _stored(ingestor, repo)
            assert _holds_m(graph)
            assert len(observations(graph)) == 1

            rust.run()

        carried = observations(rust.graph)
        assert len(carried) == 1
        fresh = Synced(repo, tmp_path / "fresh")
        _assert_same(
            fresh.graph, [line for line in rust.graph if line not in carried], "graph"
        )

    def test_a_sync_stopped_before_hand_back_keeps_captured_receiver_method_calls(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Editing sibling `p/other.go` re-parses `p/t.go` (same Go package)
        # while leaving caller `q/q.go` out of the re-parse, so `q -> T.M` is
        # captured. A stop landing after `go_engine.go_index` and before
        # `hand_back` registers `T.M` must still finish handing back on
        # cleanup so the captured CALLS edge is restored instead of dropped.
        t_source = "package p\n\ntype T struct{}\n\nfunc (T) M() int { return 1 }\n"
        other_source = "package p\n\nfunc Other() int { return 1 }\n"
        q_source = (
            'package q\n\nimport "example.com/m/p"\n\n'
            "func Call() int { return p.T{}.M() }\n"
        )
        repo = _repo(
            tmp_path / "repo",
            {"p/t.go": t_source, "p/other.go": other_source, "q/q.go": q_source},
        )
        own_state = tmp_path / "rust" / "state"
        expected_edge = (f'"{_PROJECT}.q.q.Call"', f'"{_PROJECT}.p.t.T.M"')

        def has_call(graph: list[str]) -> bool:
            return any(
                line.startswith("E\tCALLS\t")
                and (line.split("\t")[3], line.split("\t")[5]) == expected_edge
                for line in graph
            )

        real_hand_back = go_engine.hand_back
        real_index = GraphUpdater._hand_back_go_index
        ours: list[bool] = []
        stopped: list[bool] = []

        def own_index(updater: GraphUpdater) -> None:
            ours[:] = [updater._state_dir == own_state]
            try:
                real_index(updater)
            finally:
                ours[:] = []

        def stop_first_hand_back(
            parts: go_engine.GoIndexParts, into: go_engine.GoRegistries
        ) -> None:
            if any(ours) and not stopped:
                stopped.append(True)
                raise _Stopped
            real_hand_back(parts, into)

        with ExitStack() as held_open:
            rust = Synced(repo, tmp_path / "rust", held_open)
            assert rust.held is not None
            assert has_call(rust.graph)
            ingestor = rust.held.ingestor
            _write(repo, {"p/other.go": other_source.replace("return 1", "return 2")})

            with monkeypatch.context() as stopping:
                stopping.setattr(GraphUpdater, "_hand_back_go_index", own_index)
                stopping.setattr(go_engine, "hand_back", stop_first_hand_back)
                with pytest.raises(_Stopped):
                    rust.run()

            assert stopped == [True]
            assert has_call(_stored(ingestor, repo))

            rust.run()

        _assert_fresh(rust, tmp_path / "fresh")

    def test_reingest_finishes_go_read_ahead_and_capture_before_write_hook(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # When a Go package is read apart during reingest, Go read-ahead,
        # left-alone filtering, and inbound/trace capture must all complete
        # BEFORE `before_write` runs: the hook sees the final scope without
        # left-alone files, and a capture error aborts with ReingestAborted
        # without invoking `before_write` or marking the graph mutated.
        from codebase_rag.graph_updater import ReingestAborted

        q_source = "package q\n\nfunc Q() int { return 1 }\n"
        repo = _repo(
            tmp_path / "repo", {_SERVER_FILE: _SERVER_SOURCE, "q/q.go": q_source}
        )

        with ExitStack() as held_open:
            rust = Synced(repo, tmp_path / "rust", held_open)
            assert rust.held is not None
            updater = rust.held
            _write(
                repo,
                {
                    _SERVER_FILE: _SERVER_SOURCE + "\n// edited\n",
                    "q/q.go": q_source + "\nfunc R() int { return 2 }\n",
                },
            )

            # Capture failure must abort before `before_write` runs.
            hook_called = False

            def should_not_run() -> None:
                nonlocal hook_called
                hook_called = True

            with monkeypatch.context() as patch:
                _out_of_reach_at_stage_6(
                    patch, repo / _SERVER_FILE, instead=_SERVER_REPLACED
                )

                def fail_capture(
                    _self: GraphUpdater, _keys: Sequence[str]
                ) -> list[ResultRow]:
                    raise RuntimeError("capture failed")

                patch.setattr(GraphUpdater, "_capture_inbound_edges", fail_capture)
                with pytest.raises(ReingestAborted, match="capture failed"):
                    updater.reingest(
                        [_SERVER_FILE, "q/q.go"], [], before_write=should_not_run
                    )

            assert not hook_called
            assert not updater.reingest_mutated

            # Normal reingest publishes final scope excluding left-alone Go file.
            seen_scopes: list[tuple[str, ...]] = []
            with monkeypatch.context() as patch:
                _out_of_reach_at_stage_6(
                    patch, repo / _SERVER_FILE, instead=_SERVER_REPLACED
                )
                updater.reingest(
                    [_SERVER_FILE, "q/q.go"],
                    [],
                    before_write=lambda: seen_scopes.append(updater.reingest_scope),
                )

            assert seen_scopes == [("q/q.go",)]
            assert updater.reingest_mutated

            rust.run()

        _assert_fresh(rust, tmp_path / "fresh")


def _keys(rng: random.Random) -> list[str]:
    folders = ["", "p", "p/sub", "q", "./r", "p//s"]
    names = ["a.go", "b_test.go", "c_linux.go", "d.py", "e.GO", "f.go.txt", "g"]
    return [
        f"{folder}/{name}" if folder else name
        for folder in folders
        for name in names
        if rng.random() < 0.7
    ]


def _beside(changed: Collection[str], walked: Iterable[str]) -> list[str]:
    """The Go files of `walked` in the folder of a Go file of `changed`,
    itself left out."""
    folders = {PurePosixPath(key).parent for key in changed if key.endswith(cs.EXT_GO)}
    return sorted(
        key
        for key in walked
        if key.endswith(cs.EXT_GO)
        and key not in changed
        and PurePosixPath(key).parent in folders
    )


class TestTheSameFolderRule:
    def test_on_a_generated_corpus(self) -> None:
        rng = random.Random(8)
        for _ in range(300):
            walked = _keys(rng)
            changed = rng.sample(walked, min(len(walked), rng.randint(0, 4)))
            changed += [key for key in _keys(rng) if rng.random() < 0.1]
            assert go_engine.go_package_siblings(changed, walked) == _beside(
                changed, walked
            ), (changed, walked)


class TestTheRelinkTable:
    @pytest.mark.parametrize(
        ("rel", "path", "relinked"),
        [
            (cs.RelationshipType.IMPLEMENTS, "p/t.go", True),
            (cs.RelationshipType.OVERRIDES, "p/t.go", True),
            (cs.RelationshipType.CALLS, "p/t.go", False),
            (cs.RelationshipType.IMPLEMENTS, "p/t.py", False),
            (cs.RelationshipType.IMPLEMENTS, None, False),
        ],
    )
    def test_names_gos_link(
        self, rel: cs.RelationshipType, path: str | None, relinked: bool
    ) -> None:
        row: ResultRow = {cs.KEY_REL: rel.value, cs.KEY_CALLER_PATH: path}
        assert graph_updater._relinked_edge(row) is relinked


class TestASyncIsTheSameEverywhere:
    def test_on_one_thread_two_and_every_core(self, tmp_path: Path) -> None:
        synced: list[Synced] = []
        for threads in (1, 2, 0):
            files, edit = SYNC_CORNERS["new_file"]
            repo = _repo(tmp_path / f"t{threads}" / "repo", files)
            made = engine_frame.new_engine(threads)
            assert made is not None
            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(engine_frame, "engine", lambda made=made: made)
                rust = Synced(repo, tmp_path / f"t{threads}" / "rust")
                _write(repo, {**edit, "p/m.go": None})
                rust.run()
            synced.append(rust)

        one = synced[0]
        assert any("\tCALLS\t" in line for line in one.graph)
        for other in synced[1:]:
            _assert_same(one.files, other.files, _FILES)
            _assert_same(one.index, other.index, _INDEX)
            _assert_same(one.graph, other.graph, "graph")
