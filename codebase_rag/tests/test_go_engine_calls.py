"""Go's calls on the Rust engine against Python's call pass.

docs/reports/PHASE3_GO.md, section 10 (step 7). Under a preview that puts Go
on Rust, a full build keeps the index the engine read and linked until
stage 7, where the engine parses each Go file again and walks its calls as
`process_calls_in_file` walks a Go file: the caller's local types, each
call's name resolved as `CallResolver` resolves it, the type checker's exact
and external sites, and the CALLS, INSTANTIATES and REFERENCES rows, with
the callable flow's finalize after every file. The run writes those rows
and records the names they left unresolved in place of Python's call pass
(`go_engine.py`). These tests index the same repository with Go on Python
and on the engine and compare the project index hand-offs and the stored
graphs line for line: every corner of the resolution (method values,
embedded promotion, generics, dot imports, the rule that a bare call never
names a method, chains, literals, closures, ranges, shadowing, build
variants, interface dispatch, factories, callable parameters and functions
passed by name), the type checker's facts on and off, and every Go snippet
the Go tests write. The rows are the same on one thread, two and every core,
at another path and under another hash seed; without a preview no run asks
for them.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import NamedTuple

import pytest

from codebase_rag import constants as cs
from codebase_rag import engine_frame, go_engine, index_engine
from codebase_rag.canonical_graph import canonical
from codebase_rag.capture import ALL_ENABLED
from codebase_rag.config import settings
from codebase_rag.graph_updater import GraphUpdater
from codebase_rag.index_engine import parse_index_engine
from codebase_rag.parser_loader import load_parsers
from codebase_rag.parsers.call_processor import CallProcessor
from codebase_rag.parsers.string_call import CONFIG_FILENAME as STRING_CALL_CONFIG
from codebase_rag.tests.fake_go_toolchain import needs_go_type_checker
from codebase_rag.tests.test_engine_go import _go_snippets
from codebase_rag.tests.test_go_call_result_receivers import VARIANT_RESULTS
from codebase_rag.tests.test_go_engine_index import _embedded_graph, _write
from codebase_rag.tests.test_go_engine_interfaces import (
    Indexed,
    _assert_same,
    _both,
)
from codebase_rag.tests.test_go_promoted_struct_methods import EMBEDDED_KINDS
from codebase_rag.tests.test_go_promoted_struct_methods import FILES as STRUCT_PROMOTION
from codebase_rag.tests.test_go_type_argument_calls import EXTERNAL_CALLBACKS
from codebase_rag.tests.test_go_type_argument_calls import FILES as TYPE_ARGUMENT_CALLS
from codebase_rag.types_defs import GoCallParts, GoCallRow

L = cs.SupportedLanguage
_PROJECT = "demo"
_REPO_ROOT = Path(__file__).resolve().parents[2]
# A deadline for the child process, not a performance assertion.
_CHILD_TIMEOUT_SECONDS = 300
_GO_TYPES_MODULE = "module example.com/m\n\ngo 1.22\n"
_UNFETCHED = "yaml"


def _nested_redeclarations(depth: int) -> str:
    """`depth` blocks nested in one function, each redeclaring `x` from the
    enclosing block's `x`: `x` is `T<n>` in block `n`."""
    parts = ["package n\n\n"]
    for n in range(depth + 1):
        parts.append(
            f"type T{n} struct{{}}\n\nfunc (T{n}) Next() T{n + 1} "
            f"{{ return T{n + 1}{{}} }}\n\nfunc (T{n}) Mark() {{}}\n\n"
        )
    parts.append("func Walk() {\n\tx := T0{}\n\tx.Mark()\n")
    for n in range(1, depth + 1):
        indent = "\t" * n
        parts.append(f"{indent}{{\n{indent}\tx := x.Next()\n{indent}\tx.Mark()\n")
    parts.extend("\t" * n + "}\n" for n in range(depth, 0, -1))
    parts.append("}\n")
    return "".join(parts)


CALL_CORNERS: dict[str, dict[str, str]] = {
    "name_choices": {
        "w/w.go": """package w
type First struct{}
func (First) Solo(){}
func (First) Draw(){}
type Second struct{}
func (Second) Draw(){}
func use(x interface{}) {
    x.Solo()
    x.Draw()
    x.Solo()
}
"""
    },
    "type_arguments": TYPE_ARGUMENT_CALLS,
    "external_callbacks": EXTERNAL_CALLBACKS,
    "struct_promotion": STRUCT_PROMOTION,
    "embedded_kinds": EMBEDDED_KINDS,
    "variant_results": VARIANT_RESULTS,
    "bare_never_method": {
        "w/w.go": (
            "package w\n\nfunc Close() {}\n\ntype T struct{}\n\n"
            "func (t T) Close() {}\n\nfunc (t T) Run() {\n\tClose()\n\tt.Close()\n}\n"
        ),
    },
    "method_values": {
        "v/v.go": (
            "package v\n\ntype S struct{}\n\nfunc (s *S) Handle() {}\n\n"
            "func register(f func()) {}\n\nfunc Wire() {\n\ts := &S{}\n"
            "\th := s.Handle\n\tregister(s.Handle)\n\t_ = h\n}\n"
        ),
    },
    "embedded": {
        "e/e.go": (
            "package e\n\ntype Inner struct{}\n\nfunc (i Inner) Ping() {}\n\n"
            "type Outer struct {\n\tInner\n\tname string\n}\n\n"
            "func (o Outer) Run() {\n\to.Ping()\n\to.Inner.Ping()\n}\n\n"
            "func Use(o Outer) {\n\to.Ping()\n}\n"
        ),
    },
    "generics": {
        "g/g.go": (
            "package g\n\ntype Box[T any] struct{ v T }\n\n"
            "func (b *Box[T]) Get() T { return b.v }\n\n"
            "func (b *Box[T]) With(v T) *Box[T] { b.v = v; return b }\n\n"
            "func NewBox[T any](v T) *Box[T] { return &Box[T]{v: v} }\n\n"
            "func Map[T, U any](xs []T, f func(T) U) []U { return nil }\n\n"
            "func Use() int {\n\tvar b Box[int]\n\tb.Get()\n"
            "\tNewBox(1).With(2).Get()\n\tMap([]int{}, func(i int) int { return i })\n"
            "\treturn NewBox[int](1).Get()\n}\n"
        ),
    },
    "dot_imports": {
        "util/u.go": "package util\n\nfunc Helper() {}\n\ntype Thing struct{}\n",
        "main.go": (
            'package main\n\nimport . "example.com/m/util"\n\n'
            "func main() {\n\tHelper()\n\t_ = Thing{}\n}\n"
        ),
    },
    "imports": {
        "util/u.go": (
            "package util\n\nfunc Helper() int { return 1 }\n\n"
            "type Client struct{}\n\nfunc New() *Client { return &Client{} }\n\n"
            "func (c *Client) Do() {}\n"
        ),
        "main.go": (
            'package main\n\nimport (\n\t"fmt"\n\tu "example.com/m/util"\n'
            '\t"gopkg.in/yaml.v3"\n)\n\nfunc main() {\n\tu.Helper()\n'
            "\tc := u.New()\n\tc.Do()\n\tu.New().Do()\n\tfmt.Println(u.Helper())\n"
            "\tyaml.Unmarshal(nil, nil)\n}\n"
        ),
    },
    "chains_and_literals": {
        "c/c.go": (
            "package c\n\ntype Point struct{ X, Y int }\n\n"
            "func (p Point) Add(q Point) Point { return p }\n\n"
            "func (p *Point) Scale(k int) *Point { return p }\n\n"
            "type Shape interface{ Area() float64 }\n\n"
            "func Make() Point { return Point{} }\n\n"
            'var origin = Point{}\n\nvar table = map[string]func(){\n\t"a": helper,\n}\n\n'
            "func helper() {}\n\nfunc Run(s interface{}) {\n\tp := Point{1, 2}\n"
            "\tp.Add(Make()).Add(origin)\n\t(&Point{}).Scale(2).Scale(3)\n"
            "\ts.(Shape).Area()\n\tMake().Add(p)\n\tfn := helper\n\tfn()\n}\n"
        ),
    },
    "closures_ranges_shadowing": {
        "r/r.go": (
            "package r\n\ntype Circle struct{}\n\nfunc (c Circle) Area() float64 { return 1 }\n\n"
            "type Square struct{}\n\nfunc (q Square) Area() float64 { return 2 }\n\n"
            "func area() float64 { return 0 }\n\n"
            "func Total(cs []Circle, qs []*Square) float64 {\n\tt := 0.0\n"
            "\tfor _, s := range cs {\n\t\tt += s.Area()\n\t}\n"
            "\tfor _, s := range qs {\n\t\tt += s.Area()\n\t}\n"
            "\ts := Circle{}\n\tif true {\n\t\ts := Square{}\n\t\ts.Area()\n\t}\n"
            "\ts.Area()\n\tf := func() float64 { return area() }\n"
            "\tarea := func() float64 { return 1 }\n\tarea()\n\treturn t + f()\n}\n"
        ),
    },
    "build_variants": {
        "p/a_linux.go": "package p\n\nfunc impl() {}\n\ntype T struct{}\n\nfunc (T) M() {}\n",
        "p/a_windows.go": "package p\n\nfunc impl() {}\n\ntype T struct{}\n\nfunc (T) M() {}\n",
        "p/run.go": "package p\n\nfunc Run(t T) {\n\timpl()\n\tt.M()\n}\n",
    },
    "dispatch": {
        "s/s.go": (
            "package s\n\ntype Shape interface {\n\tArea() float64\n}\n\n"
            "type Square struct{}\n\nfunc (q Square) Area() float64 { return 1 }\n\n"
            "type Circle struct{}\n\nfunc (c *Circle) Area() float64 { return 2 }\n\n"
            "func Total(x Shape) float64 {\n\treturn x.Area()\n}\n"
        ),
    },
    "callable_flow": {
        "f/f.go": (
            "package f\n\nfunc greet() {}\n\nfunc run(fn func()) {\n\tfn()\n"
            "\tgo func() { fn() }()\n}\n\nfunc pass(fn func()) {\n\trun(fn)\n}\n\n"
            "func wrap() func(func()) { return run }\n\n"
            "func Main() {\n\trun(greet)\n\tpass(greet)\n\tw := wrap()\n\tw(greet)\n}\n"
        ),
    },
    # A callable passed by name is resolved as a call by that name is: the
    # local it names, not the package function it shadows (#2571), a sibling
    # file's function exactly, and never a method (#3783).
    "passed_local": {
        "p/p.go": (
            "package p\n\nfunc authors(authors []string) int {\n"
            "\treturn len(authors)\n}\n"
        ),
    },
    "passed_sibling": {
        "p/a.go": "package p\n\nfunc handler() {}\n",
        "p/b.go": (
            'package p\n\nimport "sort"\n\nfunc Use(xs []int) {\n'
            "\tsort.Slice(xs, handler)\n}\n"
        ),
    },
    # A function value stored in a composite literal is resolved in its
    # caller: a parameter of its name makes the sibling file's function a
    # guess, and with none it stays exact.
    "table_shadowed": {
        "p/a.go": "package p\n\nfunc handler(i, j int) bool { return i < j }\n",
        "p/b.go": (
            "package p\n\nfunc TableParam(handler func(int, int) bool) {\n"
            "\txs := []func(int, int) bool{handler}\n\t_ = xs\n}\n\n"
            "func TablePkg() {\n\txs := []func(int, int) bool{handler}\n\t_ = xs\n}\n"
        ),
    },
    "passed_bare_name": {
        "p/p.go": (
            'package p\n\nimport "fmt"\n\ntype T struct{}\n\n'
            'func (t T) format() string { return "" }\n\n'
            "func (t T) Printf(format string) {\n\tfmt.Println(format)\n}\n"
        ),
    },
    # The local hides the function only where it is in scope, so a passed
    # name is resolved at its own position: before an inner block declaring
    # the name, or after the block closes, it is the package's function
    # (PR #3829 review). A factory bound there stays exact.
    "passed_around_block": {
        "p/p.go": (
            'package p\n\nimport "sort"\n\n'
            "func helper(i, j int) bool { return i < j }\n\n"
            "func run(f func(int, int) bool) bool { return f(1, 2) }\n\n"
            "func Before(xs []int) {\n\tsort.Slice(xs, helper)\n\tkept := helper\n"
            "\t_ = kept\n\tif true {\n\t\thelper := 1\n\t\t_ = helper + 1\n\t}\n}\n\n"
            "func After(xs []int) func(int, int) bool {\n\tif true {\n"
            "\t\thelper := 1\n\t\t_ = helper + 1\n\t}\n\tsort.Slice(xs, helper)\n"
            "\tkept := helper\n\t_ = kept\n\trun(helper)\n\treturn helper\n}\n"
        ),
    },
    "passed_inside_block": {
        "p/p.go": (
            'package p\n\nimport "sort"\n\n'
            "func helper(i, j int) bool { return i < j }\n\n"
            "func Inside(xs []int) {\n\tif true {\n"
            "\t\thelper := func(i, j int) bool { return i > j }\n"
            "\t\tsort.Slice(xs, helper)\n\t}\n}\n"
        ),
    },
    "factory_after_block": {
        "p/p.go": (
            "package p\n\nfunc helper(i, j int) bool { return i < j }\n\n"
            "func factory() func(int, int) bool { return helper }\n\n"
            "func Alias() {\n\tif true {\n\t\tfactory := 1\n\t\t_ = factory + 1\n"
            "\t}\n\tf := factory()\n\tf(1, 2)\n}\n"
        ),
    },
    # A factory hands back a function by name or through its package, read
    # out of the return's expression list and called through the local the
    # factory's call is bound to in its own position; two values, or a
    # parameter of the function's name, hand back nothing exact (#3834).
    "returned_callables": {
        "go.mod": _GO_TYPES_MODULE,
        "util/u.go": "package util\n\nfunc Helper() {}\n",
        "r/r.go": (
            'package r\n\nimport "example.com/m/util"\n\n'
            "func helper() {}\n\nfunc other() {}\n\n"
            "func named() func() { return helper }\n\n"
            "func selected() func() { return util.Helper }\n\n"
            "func pair() (func(), error) { return helper, nil }\n\n"
            "func shadowed(helper func()) func() { return helper }\n\n"
            "func Named() {\n\tf := named()\n\tf()\n}\n\n"
            "func Selected() {\n\tn, f := 1, selected()\n\t_ = n\n\tf()\n}\n\n"
            "func Pair() {\n\tf, _ := pair()\n\tf()\n}\n\n"
            "func Shadowed() {\n\tf := shadowed(other)\n\tf()\n}\n"
        ),
    },
    "self_receivers": {
        "o/o.go": (
            "package o\n\ntype T struct{ next *T }\n\nfunc (self *T) A() { self.B() }\n\n"
            "func (self *T) B() { self.next.A() }\n\nfunc (t *T) C() { t.next.next.B() }\n"
        ),
    },
    # `Core.cs`'s `namespace Util` holds `demo.Core.Util.<name>` under Go's
    # module of `Core/Util.go` (#3944 review), so Go's `Helper` and `T` are
    # their `@line` variants, and Python's resolver reads its one registry.
    "held_function": {
        "Core.cs": "namespace Util {\n    public class Helper {}\n}\n",
        "Core/Util.go": (
            "package util\n\nfunc Helper() {}\n\nfunc Use() {\n\tHelper()\n}\n"
        ),
        "Core/x.go": "package util\n\nfunc Other() {\n\tHelper()\n\tf := Helper\n\tf()\n}\n",
    },
    # Each block's `x := x.Next()` reads the enclosing block's `x`, whose
    # type is inferred once per caller (PR #3950 review).
    "nested_redeclarations": {"n/n.go": _nested_redeclarations(8)},
    # A sibling file's result types each package's local, from the one
    # table of free functions a run builds (PR #3950 review).
    "sibling_results": {
        "a/new.go": (
            "package a\n\ntype T struct{}\n\nfunc (t *T) Run() {}\n\n"
            "func New() *T { return nil }\n"
        ),
        "a/use.go": "package a\n\nfunc Use() {\n\tx := New()\n\tx.Run()\n}\n",
        "b/new.go": (
            "package b\n\ntype U struct{}\n\nfunc (u *U) Run() {}\n\n"
            "func New() *U { return nil }\n"
        ),
        "b/use.go": "package b\n\nfunc Use() {\n\tx := New()\n\tx.Run()\n}\n",
    },
    # A factory in a chain is its package's function of that name: not a
    # method of it, nor a subpackage's (PR #3950 review).
    "factory_suffix": {
        "q/f.go": (
            "package q\n\ntype T struct{}\n\nfunc (t *T) Run() {}\n\n"
            "func Factory() *T { return &T{} }\n\ntype W struct{}\n\n"
            "func (w *W) Run() {}\n\nfunc (w *W) Factory() *W { return w }\n"
        ),
        "q/use.go": "package q\n\nfunc Use() {\n\tFactory().Run()\n}\n",
        "q/sub/f.go": (
            "package sub\n\ntype V struct{}\n\nfunc (v *V) Run() {}\n\n"
            "func Factory() *V { return &V{} }\n"
        ),
    },
    # Two builds' bodies of one method on a shared type: the second is
    # `T.M@3`, recorded at its declaration as well as its name, so each
    # body's calls are its own copy's (#3951, #3952).
    "variant_receiver_bodies": {
        "p/t.go": "package p\n\ntype T struct{}\n\nfunc a() {}\n\nfunc b() {}\n",
        "p/m_linux.go": "package p\n\nfunc (T) M() {\n\ta()\n}\n",
        "p/m_windows.go": "package p\n\nfunc (T) M() {\n\tb()\n}\n",
    },
    # No method hangs off `T`: Python's receiver placement names them
    # otherwise than step 4's, which is step 4's to settle.
    "held_type": {
        "Core.cs": "namespace Util {\n    public class T {}\n}\n",
        "Core/Util.go": (
            "package util\n\ntype T struct{ N int }\n\n"
            "func New() T { return T{} }\n\n"
            "func Use() *T {\n\tvar t T\n\t_ = t\n\treturn &T{N: 1}\n}\n"
        ),
        "Core/x.go": "package util\n\nfunc Other() T { return T{N: 2} }\n",
    },
}


# A dispatcher `.cgr.toml` declares, naming a SQL routine and a Go function
# in its first argument.
STRING_DISPATCH: dict[str, str] = {
    STRING_CALL_CONFIG: '[[string_calls]]\ncallee = "callProc"\narg_index = 0\n',
    "db/app.sql": (
        "CREATE FUNCTION app.refresh() RETURNS void AS $$ BEGIN END; $$ "
        "LANGUAGE plpgsql;\n"
    ),
    "w/w.go": (
        "package w\n\nfunc callProc(name string) {}\n\nfunc reload() {}\n\n"
        'func Run() {\n\tcallProc("app.refresh")\n\tcallProc("reload")\n}\n'
    ),
}


@pytest.fixture(autouse=True)
def _without_the_type_checker(monkeypatch: pytest.MonkeyPatch) -> None:
    # The names decide on these; the type checker's own tests follow.
    monkeypatch.setattr(settings, "GO_FRONTEND", cs.GoFrontend.TREESITTER)


class Calls:
    """Each call pass a test's runs took from the engine, by the run's
    unresolved-references map: a run that never asked would compare Python
    with itself."""

    def __init__(self) -> None:
        self.made: list[tuple[dict[str, set[str]], GoCallParts]] = []

    def of(self, indexed: Indexed) -> list[GoCallParts]:
        held = indexed.updater.factory.import_processor.unresolved_references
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


def _rows(found: GoCallParts) -> list[tuple[str, str, str, str, str]]:
    return [row[:5] for file in found.files for row in file.rows] + [
        row[:5] for row in found.flow_rows
    ]


@pytest.mark.usefixtures("go_previewed")
class TestTheEnginesCallsArePythons:
    @pytest.mark.parametrize("corner", sorted(CALL_CORNERS))
    def test_on_each_corner_of_the_resolution(
        self, corner: str, tmp_path: Path, called: Calls
    ) -> None:
        repo = _write(tmp_path / "repo", CALL_CORNERS[corner])

        python, rust = _both(repo, tmp_path)

        (found,) = called.of(rust)
        assert found.files
        _assert_same(python, rust)

    def test_the_corners_hold_what_the_resolution_decides(
        self, tmp_path: Path, called: Calls
    ) -> None:
        # The comparison above would pass on two empty passes: these do not.
        files = {
            f"{name}/{rel}": text
            for name in (
                "bare_never_method",
                "dispatch",
                "callable_flow",
                "variant_receiver_bodies",
            )
            for rel, text in CALL_CORNERS[name].items()
        }
        repo = _write(tmp_path / "repo", files)

        rust = Indexed(repo, tmp_path / "rust", f"{L.GO}=rust")

        (found,) = called.of(rust)
        rows = _rows(found)
        bare = "demo.bare_never_method.w.w"
        # `Close()` on line 10 names the package's function, never the
        # method (#3783); `t.Close()` on line 11 names the method.
        bare_calls = {
            (dict(row[5])[cs.KEY_LINE], row[4])
            for file in found.files
            for row in file.rows
            if row[1] == f"{bare}.T.Run" and row[2] == cs.RelationshipType.CALLS
        }
        assert bare_calls == {(10, f"{bare}.Close"), (11, f"{bare}.T.Close")}
        dispatch = "demo.dispatch.s.s"
        assert any(
            row[1] == f"{dispatch}.Total" and row[4] == f"{dispatch}.Square.Area"
            for row in rows
        )
        flow = "demo.callable_flow.f.f"
        assert any(
            row[1] == f"{flow}.run" and row[4] == f"{flow}.greet"
            for row in found.flow_rows
        )
        # Each build's copy of `T.M` calls out of its own body (#3951).
        variants = "demo.variant_receiver_bodies.p.t"
        assert {
            (row[1], row[4])
            for row in rows
            if row[1].startswith(f"{variants}.T.M")
            and row[2] == cs.RelationshipType.CALLS
        } == {
            (f"{variants}.T.M", f"{variants}.a"),
            (f"{variants}.T.M@3", f"{variants}.b"),
        }

    def test_on_every_go_snippet_the_tests_write(
        self, tmp_path: Path, called: Calls
    ) -> None:
        snippets = _go_snippets()
        files = {
            f"s{index:04d}/s.go": source.decode(cs.ENCODING_UTF8, errors="replace")
            for index, source in enumerate(snippets)
        }
        repo = _write(tmp_path / "repo", files)

        python, rust = _both(repo, tmp_path)

        assert len(snippets) > 400
        (found,) = called.of(rust)
        # The corpus must keep exercising the pass.
        assert sum(len(file.rows) for file in found.files) > 1000
        assert found.flow_rows
        _assert_same(python, rust)


@pytest.mark.usefixtures("go_previewed")
class TestWithTheTypeChecker:
    @pytest.mark.parametrize(
        "corner",
        ["imports", "embedded", "dispatch", "chains_and_literals", "type_arguments"],
    )
    def test_its_sites_resolve_as_pythons_do(
        self,
        corner: str,
        tmp_path: Path,
        called: Calls,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        needs_go_type_checker()
        monkeypatch.setattr(settings, "GO_FRONTEND", cs.GoFrontend.GOTYPES)
        # Without the module the type checker would have to fetch.
        files = {
            rel: "".join(
                line
                for line in text.splitlines(keepends=True)
                if _UNFETCHED not in line
            )
            for rel, text in CALL_CORNERS[corner].items()
        }
        repo = _write(tmp_path / "repo", {**files, "go.mod": _GO_TYPES_MODULE})

        python, rust = _both(repo, tmp_path)

        (found,) = called.of(rust)
        if not rust.updater.factory.definition_processor.go_call_sites:
            pytest.skip("the go/types helper could not build here")
        assert found.files
        _assert_same(python, rust)


@pytest.mark.usefixtures("go_previewed")
class TestTheRunTakesTheEnginesCalls:
    def test_pythons_call_pass_walks_no_go_file(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, called: Calls
    ) -> None:
        walked: list[tuple[CallProcessor, Path, cs.SupportedLanguage]] = []
        real = CallProcessor.process_calls_in_file

        def counted(self: CallProcessor, file_path: Path, *args, **kwargs) -> None:
            walked.append((self, file_path, args[1]))
            real(self, file_path, *args, **kwargs)

        monkeypatch.setattr(CallProcessor, "process_calls_in_file", counted)
        repo = _write(tmp_path / "repo", CALL_CORNERS["imports"])

        rust = Indexed(repo, tmp_path / "rust", f"{L.GO}=rust")

        assert called.of(rust)
        # This run's own walks: `--engine-mode both` indexes the repository
        # twice more, once all on Python.
        processor = rust.updater.factory.call_processor
        assert [
            path
            for walker, path, language in walked
            if walker is processor and language == L.GO
        ] == []

    def test_a_row_the_engine_leaves_out_leaves_the_graph(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Python's own call pass never walks a Go file: only the engine's rows
        # reach the run, so a row dropped from them is gone. Only from this
        # test's own run: `--engine-mode both` indexes the repository again.
        real = go_engine.hand_back_calls
        dropped: list[GoCallRow] = []

        def without_helper(
            found: GoCallParts,
            unresolved: dict[str, set[str]],
            sink: go_engine.IngestorProtocol,
        ) -> None:
            if not dropped:
                kept = []
                for file in found.files:
                    rows = [row for row in file.rows if "Helper" not in row[4]]
                    dropped.extend(row for row in file.rows if "Helper" in row[4])
                    kept.append(file._replace(rows=rows))
                found = found._replace(files=kept)
            real(found, unresolved, sink)

        monkeypatch.setattr(go_engine, "hand_back_calls", without_helper)
        repo = _write(tmp_path / "repo", CALL_CORNERS["imports"])

        rust = Indexed(repo, tmp_path / "rust", f"{L.GO}=rust")

        assert any(row[2] == cs.RelationshipType.CALLS for row in dropped)
        assert any("\tCALLS\t" in line and "New" in line for line in rust.graph)
        assert not any("\tCALLS\t" in line and "Helper" in line for line in rust.graph)

    # On a build that lists no language: Go's own lists it since step 10.
    @pytest.mark.usefixtures("engine_lists_nothing")
    def test_without_a_preview_no_run_asks_the_engine(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, called: Calls
    ) -> None:
        monkeypatch.setattr(index_engine, "PREVIEW", frozenset())
        repo = _write(tmp_path / "repo", CALL_CORNERS["dispatch"])

        Indexed(repo, tmp_path / "rust", f"{L.GO}=rust")

        assert called.made == []

    def test_with_the_io_group_on_the_engine_walks_them_too(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, called: Calls
    ) -> None:
        # Since step 9 the I/O group's walks read Go's callers from the
        # engine (test_go_engine_io_view.py), so its call pass runs with them.
        monkeypatch.setattr(
            "codebase_rag.graph_updater.default_capture", lambda: ALL_ENABLED
        )
        repo = _write(tmp_path / "repo", CALL_CORNERS["dispatch"])

        rust = Indexed(repo, tmp_path / "rust", f"{L.GO}=rust")

        (found,) = called.of(rust)
        assert all(file.callers for file in found.files)

    def test_a_declared_string_dispatch_keeps_pythons_pass(
        self, tmp_path: Path, called: Calls
    ) -> None:
        # Python's pass adds an edge to what a declared dispatcher names in a
        # string beside the edge to the dispatcher; the engine has no such
        # edge, so such a run walks Go's calls in Python (PR #3950 review).
        repo = _write(tmp_path / "repo", STRING_DISPATCH)

        python, rust = _both(repo, tmp_path)

        caller = '"demo.w.w.Run"'
        for routine in ('"demo.db.app.app.refresh"', '"demo.w.w.reload"'):
            assert any(
                "\tCALLS\t" in line and caller in line and routine in line
                for line in python.graph
            )
        _assert_same(python, rust)
        assert called.of(rust) == []

    def test_a_file_it_cannot_read_again_is_marked_for_the_next_sync(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, called: Calls
    ) -> None:
        # Read by the hash pass, out of reach by stage 7: its calls are
        # missing, so its unchanged hash must not let the next sync skip it
        # (PR #3950 review).
        repo = _write(tmp_path / "repo", CALL_CORNERS["passed_sibling"])
        _out_of_reach_at_stage_7(
            monkeypatch, repo / "p" / "b.go", as_folder=True, back=True
        )

        rust = Indexed(repo, tmp_path / "rust", f"{L.GO}=rust")

        hashes = json.loads(
            (tmp_path / "rust" / "state" / cs.HASH_CACHE_FILENAME).read_text(
                encoding=cs.ENCODING_UTF8
            )
        )
        assert hashes["p/b.go"] == cs.HASH_CACHE_UNREADABLE
        assert hashes["p/a.go"] != cs.HASH_CACHE_UNREADABLE
        (found,) = called.of(rust)
        assert found.unreadable == ["p/b.go"]
        assert [file.path for file in found.files] == ["p/a.go"]

    def test_a_file_gone_at_stage_7_and_back_is_read_again(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Back with the same bytes before the run ends, its hash would say
        # it is unchanged and the next sync would leave its calls missing
        # (PR #3950 review).
        repo = _write(tmp_path / "repo", _CALLER_AND_CALLEE)
        _out_of_reach_at_stage_7(
            monkeypatch, repo / "p" / "b.go", as_folder=False, back=True
        )

        first, second = _two_syncs(repo, tmp_path / "rust")

        assert first.hashes["p/b.go"] == cs.HASH_CACHE_UNREADABLE
        assert _USE_CALLS_HELPER not in first.calls
        assert _USE_CALLS_HELPER in second.calls
        assert second.hashes["p/b.go"] != cs.HASH_CACHE_UNREADABLE

    def test_a_file_gone_at_stage_7_for_good_is_deleted_by_the_next_sync(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The mark does not keep a file gone for good: the next sync
        # reconciles the cache's names whatever their hashes hold.
        repo = _write(tmp_path / "repo", _CALLER_AND_CALLEE)
        _out_of_reach_at_stage_7(
            monkeypatch, repo / "p" / "b.go", as_folder=False, back=False
        )

        first, second = _two_syncs(repo, tmp_path / "rust")

        assert first.hashes["p/b.go"] == cs.HASH_CACHE_UNREADABLE
        assert "p/b.go" not in second.hashes
        assert not any('"demo.p.b' in line for line in second.graph)
        assert any('"demo.p.a.helper"' in line for line in second.graph)


# A caller in one file of a package and its callee in another.
_CALLER_AND_CALLEE: dict[str, str] = {
    "p/a.go": "package p\n\nfunc helper() {}\n",
    "p/b.go": "package p\n\nfunc Use() {\n\thelper()\n}\n",
}
_USE_CALLS_HELPER = ("demo.p.b.Use", "demo.p.a.helper")


def _out_of_reach_at_stage_7(
    monkeypatch: pytest.MonkeyPatch, path: Path, *, as_folder: bool, back: bool
) -> None:
    """The first run's stage 7 finds `path` gone, or a folder in its place
    when `as_folder`, and it is back with its bytes once stage 7 ends when
    `back`. Only the first run's: `--engine-mode both` indexes the
    repository again, and a later sync reads what is there."""
    text = path.read_bytes()
    real = GraphUpdater._run_go_calls_on_the_engine
    taken: list[Path] = []

    def out_of_reach(updater: GraphUpdater, paths: list[Path]) -> None:
        if taken:
            real(updater, paths)
            return
        taken.append(path)
        path.unlink()
        if as_folder:
            path.mkdir()
        try:
            real(updater, paths)
        finally:
            if as_folder:
                path.rmdir()
            if back:
                path.write_bytes(text)

    monkeypatch.setattr(GraphUpdater, "_run_go_calls_on_the_engine", out_of_reach)


class Synced(NamedTuple):
    """What one sync left: the hash cache it published, its graph's CALLS
    as (caller, callee), and the graph as lines."""

    hashes: dict[str, str]
    calls: set[tuple[str, str]]
    graph: list[str]


def _two_syncs(repo: Path, scratch: Path) -> tuple[Synced, Synced]:
    """`repo` indexed afresh with Go on the engine, then synced again by a
    new updater on the same graph and state, as `cgr` syncs it."""
    parsers, queries = load_parsers()
    if L.GO not in parsers:
        pytest.skip("go parser not available")
    synced: list[Synced] = []
    with _embedded_graph(scratch / "graph.sqlite") as ingestor:
        for force in (True, False):
            GraphUpdater(
                ingestor=ingestor,
                repo_path=repo,
                parsers=parsers,
                queries=queries,
                project_name=_PROJECT,
                skip_embeddings=True,
                state_dir=scratch / "state",
                index_engine=parse_index_engine(f"{L.GO}=rust"),
            ).run(force=force)
            export = json.loads(
                json.dumps(ingestor.export_graph_to_dict(), ensure_ascii=False)
            )
            hashes = json.loads(
                (scratch / "state" / cs.HASH_CACHE_FILENAME).read_text(
                    encoding=cs.ENCODING_UTF8
                )
            )
            graph = canonical(export, repo)
            calls = {
                (fields[3].strip('"'), fields[5].strip('"'))
                for line in graph
                if (fields := line.split("\t"))[1] == cs.RelationshipType.CALLS
            }
            synced.append(Synced(hashes, calls, graph))
    return synced[0], synced[1]


def _engine_calls(repo: Path, threads: int) -> GoCallParts:
    """The engine's call pass over every Go file of `repo`, on `threads`,
    with no type checker run."""
    files = sorted(
        (path.relative_to(repo).as_posix(), path)
        for path in repo.rglob("*")
        if path.is_file()
    )
    claims = [
        engine_frame.ModuleClaim(index, rel, L.GO)
        for index, (rel, _path) in enumerate(files)
        if rel.endswith(cs.EXT_GO)
    ]
    made = engine_frame.new_engine(threads)
    assert made is not None, "the extension lacks the engine; rebuild the crate"
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(engine_frame, "engine", lambda: made)
        parts, held = go_engine.go_index(
            repo, _PROJECT, dict(files), claims, [], None, None
        )
        go_engine.go_link(held, parts.imports, (), go_engine.GoFacts((), (), (), ()))
        return go_engine.go_calls(
            held,
            [claim.rel_path for claim in claims],
            go_engine.GoCallFacts({}, (), ()),
        )


@pytest.fixture(scope="module")
def calls_repo(tmp_path_factory: pytest.TempPathFactory) -> Path:
    files = {
        f"s{index:04d}/s.go": source.decode(cs.ENCODING_UTF8, errors="replace")
        for index, source in enumerate(_go_snippets())
    }
    files.update(
        (f"c_{corner}/{rel}", text)
        for corner, corner_files in CALL_CORNERS.items()
        for rel, text in corner_files.items()
    )
    return _write(tmp_path_factory.mktemp("go_calls") / "repo", files)


class TestTheEnginesCallsAreTheSameEverywhere:
    def test_on_one_thread_two_and_every_core(self, calls_repo: Path) -> None:
        one = _engine_calls(calls_repo, 1)

        assert sum(len(file.rows) for file in one.files) > 1000
        assert _engine_calls(calls_repo, 2) == one
        assert _engine_calls(calls_repo, 0) == one

    def test_at_another_path_and_under_another_hash_seed(
        self, calls_repo: Path, tmp_path: Path
    ) -> None:
        moved = tmp_path / "elsewhere" / "repo"
        shutil.copytree(calls_repo, moved)
        written = []
        for seed, repo in (("1", calls_repo), ("4242", moved)):
            out = tmp_path / f"calls-{seed}.txt"
            subprocess.run(
                [sys.executable, "-c", _CHILD, str(repo), str(out)],
                check=True,
                cwd=_REPO_ROOT,
                env={**os.environ, "PYTHONHASHSEED": seed},
                timeout=_CHILD_TIMEOUT_SECONDS,
            )
            written.append(out.read_bytes())

        assert written[0] == written[1]
        assert written[0].count(b"\n") > 1000


# Writes the engine's call pass over a repository, as the hand-back takes
# it, in a process of its own: its hash seed and its path are the test's.
_CHILD = r"""
import sys
from pathlib import Path
from codebase_rag import constants as cs, engine_frame, go_engine
repo, out = Path(sys.argv[1]), Path(sys.argv[2])
files = sorted((p.relative_to(repo).as_posix(), p) for p in repo.rglob("*") if p.is_file())
claims = [engine_frame.ModuleClaim(i, rel, cs.SupportedLanguage.GO)
          for i, (rel, _p) in enumerate(files) if rel.endswith(cs.EXT_GO)]
parts, held = go_engine.go_index(repo, "demo", dict(files), claims, [], None, None)
go_engine.go_link(held, parts.imports, (), go_engine.GoFacts((), (), (), ()))
found = go_engine.go_calls(held, [c.rel_path for c in claims], go_engine.GoCallFacts({}, (), ()))
lines = [repr(row) for file in found.files for row in file.rows]
lines += [repr((file.path, file.module_qn, list(file.unresolved))) for file in found.files]
lines += [repr(row) for row in found.flow_rows]
out.write_text("\n".join(lines) + "\n", encoding="utf-8")
"""


class TestTheNames:
    def test_the_rows_carry_the_graphs_names(self) -> None:
        made = engine_frame.engine()
        if made is None or not hasattr(made, cs.EG_RUST_GO_CALLS):
            pytest.skip("the extension lacks the Go engine's call pass")
        names = {
            "CALLS": cs.RelationshipType.CALLS,
            "REFERENCES": cs.RelationshipType.REFERENCES,
            "INSTANTIATES": cs.RelationshipType.INSTANTIATES,
            "MODULE": cs.NodeLabel.MODULE,
            "FUNCTION": cs.NodeLabel.FUNCTION,
            "METHOD": cs.NodeLabel.METHOD,
            "CLASS": cs.NodeLabel.CLASS,
            "INTERFACE": cs.NodeLabel.INTERFACE,
            "TYPE": cs.NodeLabel.TYPE,
            "KEY_LINE": cs.KEY_LINE,
            "KEY_COL": cs.KEY_COL,
            "KEY_END_LINE": cs.KEY_END_LINE,
            "KEY_END_COL": cs.KEY_END_COL,
            "KEY_ARG_COUNT": cs.KEY_ARG_COUNT,
            "KEY_KWARG_NAMES": cs.KEY_KWARG_NAMES,
            "KEY_SPREAD_ARGS": cs.KEY_SPREAD_ARGS,
            "KEY_RESOLUTION": cs.KEY_RESOLUTION,
            "KEY_CANDIDATES": cs.KEY_CANDIDATES,
            "KEY_HEURISTIC_KIND": cs.KEY_HEURISTIC_KIND,
            "UNIQUE_NAME": cs.HeuristicKind.UNIQUE_NAME,
            "RANKED": cs.HeuristicKind.RANKED,
            "BUILD_VARIANT": cs.HeuristicKind.BUILD_VARIANT,
            "DISPATCH": cs.HeuristicKind.DISPATCH,
            "REDIRECTED": cs.HeuristicKind.REDIRECTED,
            "KEY_VIA_PARAM": cs.KEY_VIA_PARAM,
            "EXACT": cs.EdgeResolution.EXACT,
            "HEURISTIC": cs.EdgeResolution.HEURISTIC,
            "OVERLOAD": cs.EdgeResolution.OVERLOAD,
            "UNTYPED_SPAN_BINDING": cs.UNTYPED_SPAN_BINDING,
            "GO_TEST_FILE_SUFFIX": cs.GO_TEST_FILE_SUFFIX,
            "DUP_QN_MARKER": cs.DUP_QN_MARKER,
        }
        assert dict(type(made).GO_CALL_NAMES) == names
        assert dict(type(made).GO_CALL_LIMITS) == {
            "MAX_RECEIVER_CHAIN_HOPS": cs.MAX_RECEIVER_CHAIN_HOPS
        }
